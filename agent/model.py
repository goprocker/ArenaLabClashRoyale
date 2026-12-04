"""Board-as-tokens policy for cr-agent (random init, no pre-trained weights).

Tokens: [CLS, STATE, HAND x4, NEXT, UNIT x64]
  UNIT  = type_emb(card/tower) + side_emb + Linear(x, y, hp)
  HAND  = card_emb + slot_emb + Linear(affordable)
  STATE = Linear(elixir, time, overtime, elixir-mult, 6 tower hp)
Heads:
  gate  [5]   = [wait logit from CLS, pointer(CLS -> hand tokens)]   (card slot incl. wait)
  tile  [576] = 18x32 tile queries (learned position + chosen card) cross-attending to the board
  value [1]   = MLP on a detached CLS

Ideas borrowed (MIT) from hastylmao/Hasty-CR tools/league/model.py: card pointer over hand
tokens + wait logit, detached value head, split play/wait vs card decoding.
"""

from __future__ import annotations

import sys
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

MAX_ENTITIES, ENT_FEATS, GLOBAL_FEATS = 64, 6, 15
OBS_DIM = MAX_ENTITIES * ENT_FEATS + GLOBAL_FEATS
COLS, ROWS, TILES, SLOTS = 18, 32, 576, 4
N_ACTIONS = 1 + SLOTS * TILES
VOCAB = 37  # 0 pad, 1..34 cards, 35 princess tower, 36 king tower
NEG = -1e9  # logit used to mask illegal actions
PARAM_LIMIT = 10_000_000  # PS-AI-02 hard limit on policy parameters
DEFAULT_CONFIG: dict[str, Any] = {"d": 128, "layers": 3, "heads": 4, "ff": 512, "dropout": 0.0}


def split_obs(obs: torch.Tensor) -> dict[str, torch.Tensor]:
    """Split the flat [B, 399] observation into entity tokens and global features."""
    b = obs.shape[0]
    ents = obs[:, : MAX_ENTITIES * ENT_FEATS].view(b, MAX_ENTITIES, ENT_FEATS)
    g = obs[:, MAX_ENTITIES * ENT_FEATS :]
    return {
        "ent_type": ents[..., 0].long(),
        "ent_side": ents[..., 1].long(),
        "ent_feat": ents[..., 2:5],
        "ent_pad": ents[..., 5] < 0.5,
        "state": g[:, :10],
        "hand": g[:, 10:14].long(),
        "next": g[:, 14].long(),
    }


def split_mask(mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """mask [B, 2305] bool -> gate mask [B, 5], tile mask [B, 4, 576]."""
    tiles = mask[:, 1:].view(-1, SLOTS, TILES)
    gate = torch.cat([mask[:, :1], tiles.any(-1)], 1)
    return gate, tiles


class Policy(nn.Module):
    """Board-as-tokens Transformer policy with gate (wait / card), tile and value heads."""

    def __init__(self, d: int = 128, layers: int = 3, heads: int = 4, ff: int = 512, dropout: float = 0.0) -> None:
        super().__init__()
        self.d = d
        self.config: dict[str, Any] = {"d": d, "layers": layers, "heads": heads, "ff": ff, "dropout": dropout}
        self.type_emb = nn.Embedding(VOCAB, d, padding_idx=0)
        self.card_emb = nn.Embedding(VOCAB, d, padding_idx=0)
        self.side_emb = nn.Embedding(2, d)
        self.slot_emb = nn.Embedding(SLOTS, d)
        self.tok_type = nn.Embedding(5, d)  # cls, state, hand, next, unit
        self.unit_in = nn.Linear(3, d)
        self.afford_in = nn.Linear(1, d)
        self.state_in = nn.Linear(10, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        layer = nn.TransformerEncoderLayer(d, heads, ff, dropout, batch_first=True, norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        # gate
        self.wait_head = nn.Linear(d, 1)
        self.card_query = nn.Linear(d, d)
        # tile head
        self.tile_pos = nn.Parameter(torch.randn(1, TILES, d) * 0.02)
        self.tile_ctx = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, d))
        self.tile_attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.tile_norm = nn.LayerNorm(d)
        self.tile_out = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        # value
        self.value_head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        # Gentle init: start as a near-uniform policy.
        nn.init.zeros_(self.tile_out[-1].weight)
        nn.init.zeros_(self.tile_out[-1].bias)

    # ------------------------------------------------------------------ trunk
    def encode(self, obs: torch.Tensor, gate_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Embed all tokens and run the Transformer trunk; returns (hidden [B,T,d], padding mask)."""
        o = split_obs(obs)
        n = obs.shape[0]
        tt = self.tok_type.weight
        units = self.type_emb(o["ent_type"]) + self.side_emb(o["ent_side"]) + self.unit_in(o["ent_feat"]) + tt[4]
        afford = gate_mask[:, 1:].float().unsqueeze(-1)
        hand = self.card_emb(o["hand"]) + self.slot_emb.weight[None] + self.afford_in(afford) + tt[2]
        nxt = (self.card_emb(o["next"]) + tt[3])[:, None]
        state = (self.state_in(o["state"]) + tt[1])[:, None]
        cls = self.cls.expand(n, -1, -1) + tt[0]
        x = torch.cat([cls, state, hand, nxt, units], 1)
        pad = torch.cat([torch.zeros(n, 7, dtype=torch.bool, device=obs.device), o["ent_pad"]], 1)
        h = self.norm(self.encoder(x, src_key_padding_mask=pad))
        return h, pad

    def forward(
        self, obs: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Returns masked gate logits [B,5], value [B], and a context for tile_logits."""
        gate_mask, tile_mask = split_mask(mask)
        h, pad = self.encode(obs, gate_mask)
        cls, hand_h = h[:, 0], h[:, 2:6]
        q = self.card_query(cls)
        slot = torch.einsum("nd,nkd->nk", q, hand_h) / self.d**0.5
        gate = torch.cat([self.wait_head(cls), slot], 1).masked_fill(~gate_mask, NEG)
        value = self.value_head(cls.detach())[:, 0]
        ctx = {"h": h, "pad": pad, "cls": cls, "hand_h": hand_h, "tile_mask": tile_mask}
        return gate, value, ctx

    def tile_logits(self, ctx: dict[str, torch.Tensor], slot: torch.Tensor) -> torch.Tensor:
        """slot: [B] long in 0..3 (hand index). Returns masked logits [B, 576]."""
        b = slot.shape[0]
        idx = torch.arange(b, device=slot.device)
        card_h = ctx["hand_h"][idx, slot]
        c = self.tile_ctx(torch.cat([ctx["cls"], card_h], -1))[:, None]
        qy = self.tile_pos.expand(b, -1, -1) + c
        a, _ = self.tile_attn(qy, ctx["h"], ctx["h"], key_padding_mask=ctx["pad"], need_weights=False)
        t = self.tile_norm(qy + a)
        logits = self.tile_out(t)[..., 0]
        return logits.masked_fill(~ctx["tile_mask"][idx, slot], NEG)

    # ------------------------------------------------------------------ acting
    @torch.no_grad()
    def act(
        self,
        obs: torch.Tensor,
        mask: torch.Tensor,
        wait_temp: float = 1.0,
        card_temp: float = 1.0,
        tile_temp: float = 1.0,
        greedy: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample actions. Split decoding: play-vs-wait at wait_temp, which card at card_temp,
        which tile at tile_temp. Returns (actions [B], decision probs [B,5], tile conf [B])."""
        gate, _value, ctx = self.forward(obs, mask)
        lq = gate_logq(gate, wait_temp, card_temp)
        q = lq.exp()
        if greedy:
            play = q[:, 0] < 0.5
            slot = gate[:, 1:].argmax(1)
        else:
            play = torch.rand_like(q[:, 0]) >= q[:, 0]
            slot = torch.distributions.Categorical(logits=lq[:, 1:]).sample()
        can_play = (gate[:, 1:] > NEG / 2).any(1)
        play = play & can_play
        slot = torch.where(can_play, slot, torch.zeros_like(slot))
        tl = self.tile_logits(ctx, slot).float() / tile_temp
        tile = tl.argmax(1) if greedy else torch.distributions.Categorical(logits=tl).sample()
        tile_conf = torch.softmax(tl, 1).gather(1, tile[:, None])[:, 0]
        actions = torch.where(play, 1 + slot * TILES + tile, torch.zeros_like(tile))
        return actions, q, tile_conf

    # ------------------------------------------------------------------ learning
    def evaluate(
        self,
        obs: torch.Tensor,
        mask: torch.Tensor,
        actions: torch.Tensor,
        wait_temp: float = 1.0,
        card_temp: float = 1.0,
        tile_temp: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Score actions under the same tempered split distribution `act` samples from.
        Returns logp, entropy, value, decision log-probs [B,5], tile log-probs for the play rows
        only [n_play,576] (None if no row played), play flag [B]."""
        gate, value, ctx = self.forward(obs, mask)
        lq = gate_logq(gate, wait_temp, card_temp)
        play = actions > 0
        slot_a = torch.where(play, (actions - 1) // TILES, torch.zeros_like(actions))
        tile_a = torch.where(play, (actions - 1) % TILES, torch.zeros_like(actions))
        gate_idx = torch.where(play, slot_a + 1, torch.zeros_like(actions))
        logp = lq.gather(1, gate_idx[:, None])[:, 0]
        entropy = -(lq.exp() * lq.clamp(min=-30)).sum(1)
        # The 576-tile head is only needed for the rows that actually played a card (~10% of
        # samples). Running it on every row costs ~10x the memory and time for nothing.
        lt = None
        if play.any():
            pi = play.nonzero(as_tuple=True)[0]
            sub = {k: v[pi] for k, v in ctx.items()}
            lt = F.log_softmax(self.tile_logits(sub, slot_a[pi]).float() / tile_temp, 1)  # [n_play, 576]
            logp = logp + torch.zeros_like(logp).scatter(0, pi, lt.gather(1, tile_a[pi][:, None])[:, 0])
            entropy = entropy + torch.zeros_like(entropy).scatter(0, pi, -(lt.exp() * lt.clamp(min=-30)).sum(1))
        return logp, entropy, value, lq, lt, play


def gate_logq(gate: torch.Tensor, wait_temp: float = 1.0, card_temp: float = 1.0) -> torch.Tensor:
    """Log-probs of the 5 decisions [wait, slot0..3] under split decoding.

    p = softmax(gate). Play-vs-wait uses the binary logit log(p_play/p_wait) sharpened by
    wait_temp (0.1 = near greedy); given "play", the slot is softmax(slot logits / card_temp)
    over legal slots. If no slot is legal, wait has probability 1."""
    g = gate.float()
    lp = F.log_softmax(g, 1)
    can_play = (g[:, 1:] > NEG / 2).any(1)
    lw = lp[:, 0]
    lplay = torch.logsumexp(lp[:, 1:], 1)
    z = (lplay - lw) / wait_temp
    lw_t = torch.where(can_play, F.logsigmoid(-z), torch.zeros_like(z))
    lplay_t = torch.where(can_play, F.logsigmoid(z), torch.full_like(z, NEG))
    lc = F.log_softmax(g[:, 1:] / card_temp, 1)
    return torch.cat([lw_t[:, None], lplay_t[:, None] + lc], 1).clamp(min=NEG)


def param_count(m: nn.Module) -> int:
    """Total number of parameters (trainable and frozen)."""
    return sum(p.numel() for p in m.parameters())


def device() -> torch.device:
    """Best available device: Apple MPS, then CUDA, then CPU."""
    return torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")


def main(config: dict[str, Any] | None = None) -> int:
    """Print the parameter count and run one smoke action; exit code 1 if over PARAM_LIMIT.

    CI runs this as its "Parameter budget" step, so a model over the PS-AI-02 limit fails the build.
    """
    m = Policy(**(config or {}))
    n = param_count(m)
    within = n < PARAM_LIMIT
    verdict = "OK" if within else "TOO BIG"
    print(f"Policy params: {n:,} ({n / 1e6:.3f} M), {n / PARAM_LIMIT:.1%} of the {PARAM_LIMIT:,} limit: {verdict}")
    obs = torch.zeros(3, OBS_DIM)
    obs[:, 384 + 10 : 384 + 15] = 1
    obs[:, 5] = 1
    mask = torch.zeros(3, N_ACTIONS, dtype=torch.bool)
    mask[:, 0] = True
    mask[:, 1 + 17 * 18 : 1 + TILES] = True
    a, p, _c = m.act(obs, mask)
    print("smoke act:", a.tolist(), "gate probs:", p[0].tolist())
    return 0 if within else 1


if __name__ == "__main__":
    sys.exit(main())
