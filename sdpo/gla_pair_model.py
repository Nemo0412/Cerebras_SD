"""Chain baselines (teacher-forced KL, D-PACE, D-PAL, GTO) for the GLA model pair:
a standalone GLA draft LM (fla-hub/gla-340M-15B or a fine-tune of it) for a GLA
target (fla-hub/gla-2.7B-100B), both sdpo/gla_lm.GLALM.

GlaPairModel reuses GdnEagleModel's forward and GTO loss unchanged and replaces
only the model-specific hooks:
  target_features  target hidden states (no aux features: the draft is a full LM)
  draft_tf         draft hidden states, teacher forced over the whole sequence
  aligned          draft logits; row t predicts token t + 1, the same row as the
                   target's (no EAGLE slot shift), so every supervised row counts
  draft_contexts   draft recurrent state after rows 0..r (chained stateful
                   forwards over the sequence) + the root logits of row r
  expand_topk_tree the deterministic top-k tree from those states with the
                   SpecLA tree interface (GLALM.tree_step: tree-masked, from the
                   committed state), in tree_paths' depth-major layout
so the GTO trees are the trees the eval (eval_gla_tree.py) drafts.
Trained by sdpo/main_gdn_eagle.py, which picks this class for a GLA target.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from gdn_eagle_model import GdnEagleModel, tree_paths
from gla_lm import GLACache, GLALM


def _load(m, dtype):
    if isinstance(m, GLALM):
        return m
    if m in (None, "", "none", "scratch"):
        raise ValueError("the GLA pair trains a pretrained draft: give --draftpath")
    return GLALM.from_pretrained(m, dtype)


class GlaPairModel(GdnEagleModel):
    def __init__(self, target_path, draft_path, dtype=torch.bfloat16, gamma=7,
                 top_k_per_depth=(4, 3, 2, 1, 1, 1, 1)):
        nn.Module.__init__(self)
        self.target_model = _load(target_path, dtype)
        for p in self.target_model.parameters():
            p.requires_grad = False
        self.target_model.eval()
        self.draft_model = _load(draft_path, dtype)
        if self.draft_model.cfg.vocab_size != self.target_model.cfg.vocab_size:
            raise ValueError("draft and target vocabularies differ")
        self.aux_layers = []
        self.ref_draft = None
        self.gamma = int(gamma)
        self.top_k_per_depth = list(top_k_per_depth)
        self.register_buffer("paths", tree_paths(self.top_k_per_depth), persistent=False)

    def init_ref_draft(self, path, dtype=torch.bfloat16):
        """Frozen copy of the initial draft: GTO's reference policy."""
        if isinstance(path, GLALM) or path not in (None, "", "none", "scratch"):
            ref = _load(path, dtype)
        else:
            ref = GLALM(dict(self.draft_model.config)).to(dtype)
            ref.load_state_dict(self.draft_model.state_dict())
        for p in ref.parameters():
            p.requires_grad = False
        self.ref_draft = ref.eval()

    # ---------------- teacher-forced passes ----------------

    @torch.no_grad()
    def target_features(self, input_ids, states=None, want_state=False):
        out = self.target_model(input_ids, states=states, want_state=want_state,
                                return_logits=False)
        return out["hidden"], None, out["states"]

    def draft_tf(self, input_ids, aux, draft=None):
        d = draft or self.draft_model
        return d(input_ids, return_logits=False)["hidden"]

    @staticmethod
    def aligned(d, h):
        return d.logits(h)

    @staticmethod
    def aligned_mask(loss_mask):
        return loss_mask

    # ---------------- draft trees (GTO) ----------------

    @torch.no_grad()
    def draft_contexts(self, d, input_ids, aux, b, rows):
        """GLACache of len(rows) rows (row j: draft state after tokens 0..rows[j]
        of sequence b), hidden and logits of rows[j] (the tree root's
        distribution, predicting token rows[j] + 1). rows ascending."""
        ids = input_ids[b:b + 1]
        L = len(d.model.layers)
        states, t, parts, hs = None, 0, [], []
        for r in rows:
            out = d(ids[:, t:r + 1], states=states, want_state=True, return_logits=False)
            states, t = out["states"], r + 1
            parts.append(states)
            hs.append(out["hidden"][:, -1])
        rec = {i: torch.cat([s[i] for s in parts], 0) for i in range(L)}
        lens = torch.tensor([r + 1 for r in rows], device=ids.device)
        hid = torch.cat(hs, 0)
        return GLACache(rec, lens), hid, d.logits(hid)

    @torch.no_grad()
    def expand_topk_tree(self, d, state, hid, root_logits, top_k):
        """Deterministic top-k tree from the C contexts of GLACache `state`.
        Returns nodes [C, n_nodes] (tree_paths layout: depth-major, child
        c of node j at index j * k + c within its depth) and leaf path scores
        [C, P] (sums of draft log-probs)."""
        C = root_logits.size(0)
        sc, tok = F.log_softmax(root_logits.float(), -1).topk(top_k[0], dim=-1)
        toks = [tok]
        buf = d.new_tree(C)
        prev_start = 0
        for dd in range(1, len(top_k)):
            n_in = toks[-1].size(1)
            if dd == 1:
                par = torch.full((C, n_in), -1, dtype=torch.long, device=tok.device)
            else:
                par = (prev_start + torch.arange(n_in, device=tok.device) // top_k[dd - 1]
                       ).expand(C, n_in)
            prev_start = buf.N
            lg = d.tree_step(state, buf, toks[-1], par)                    # [C, n_in, V]
            csc, ctok = F.log_softmax(lg.float(), -1).topk(top_k[dd], dim=-1)
            sc = (sc.unsqueeze(-1) + csc).reshape(C, -1)
            toks.append(ctok.reshape(C, -1))
        return torch.cat(toks, dim=1), sc
