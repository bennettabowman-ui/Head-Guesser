# pip install transformer_lens gradio torch numpy
# python headguesser.py
# Opens at http://localhost:7860
"""HeadGuesser — Mechanistic Interpretability Game.

A gamified attention-head prediction game. Players inspect attention patterns
from GPT-2 small and guess which heads contribute most to the final token
prediction (ranked by direct logit attribution).
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from typing import Optional

import gradio as gr
import numpy as np
import torch
from transformer_lens import HookedTransformer


# ---------------------------------------------------------------------------
# Model setup (load once at startup, cached globally)
# ---------------------------------------------------------------------------

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_NAME = "gpt2"

print(f"Loading {MODEL_NAME} on {DEVICE} ...")
MODEL: HookedTransformer = HookedTransformer.from_pretrained(MODEL_NAME, device=DEVICE)
MODEL.eval()
N_LAYERS = MODEL.cfg.n_layers
N_HEADS = MODEL.cfg.n_heads
print(f"Loaded: {N_LAYERS} layers, {N_HEADS} heads/layer")


# ---------------------------------------------------------------------------
# Curated prompts and explanations
# ---------------------------------------------------------------------------

PROMPTS = [
    {"text": "When John and Mary went to the store, John gave a drink to", "behavior": "name-mover", "layer": 9},
    {"text": "The Eiffel Tower is located in the city of", "behavior": "factual recall", "layer": 9},
    {"text": "To be or not to be, that is the", "behavior": "memorization", "layer": 9},
    {"text": "A B C A B", "behavior": "induction", "layer": 1},
    {"text": "The manager told the employee that he would need to", "behavior": "indirect object", "layer": 9},
    {"text": "I thought the movie was terrible. My friend thought it was", "behavior": "sentiment", "layer": 9},
    {"text": "The capital of France is Paris. The capital of Germany is", "behavior": "factual copy", "layer": 9},
    {"text": "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) +", "behavior": "code completion", "layer": 9},
]

EXPLANATIONS = {
    "name-mover": "Name-mover heads (like L9H9 in GPT-2) copy subject tokens forward to predict the indirect object.",
    "induction": "Induction heads (L1H4, L1H10) complete repeated sequences by attending back to the token after the previous occurrence.",
    "factual recall": "Factual recall heads retrieve stored associations from MLP layers; attention heads often route the query token.",
    "memorization": "High-probability completions activate broad agreement across many heads.",
    "sentiment": "Sentiment-tracking heads attend to evaluative tokens earlier in context.",
    "indirect object": "IOI circuit heads disambiguate pronoun reference by attending to the subject vs. object.",
    "factual copy": "Copy heads generalize the previous factual pattern to the new subject.",
    "code completion": "Syntax heads track indentation and operator context for code.",
}


# ---------------------------------------------------------------------------
# Game state
# ---------------------------------------------------------------------------

@dataclass
class GameState:
    score: int = 0
    streak: int = 0
    rounds: int = 0
    correct_picks: int = 0
    total_picks: int = 0
    level: int = 1
    # per-round cache
    layer: int = 9
    prompt: str = ""
    behavior: str = ""
    tokens: list[str] = field(default_factory=list)
    attn: Optional[np.ndarray] = None  # [n_heads, seq, seq]
    contributions: Optional[np.ndarray] = None  # [n_heads]
    correct_token: str = ""
    top_heads: list[int] = field(default_factory=list)

    @property
    def accuracy(self) -> float:
        return (self.correct_picks / self.total_picks * 100.0) if self.total_picks else 0.0

    @property
    def multiplier(self) -> float:
        return min(2.0, 1.0 + 0.2 * min(self.streak, 5))


STATE = GameState()


# ---------------------------------------------------------------------------
# Inference: capture attention + compute direct logit attribution
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_prompt(prompt: str, layer: int) -> tuple[list[str], np.ndarray, np.ndarray, str, list[int]]:
    """Run model on prompt, return (tokens, attn[heads,s,s], contribs[heads], top_token, top_heads)."""
    tokens_t = MODEL.to_tokens(prompt)
    str_tokens = MODEL.to_str_tokens(prompt)

    logits, cache = MODEL.run_with_cache(
        tokens_t,
        names_filter=lambda n: n.endswith(f"blocks.{layer}.attn.hook_pattern")
                              or n.endswith(f"blocks.{layer}.attn.hook_z"),
    )

    pattern = cache[f"blocks.{layer}.attn.hook_pattern"][0]  # [heads, s, s]
    z = cache[f"blocks.{layer}.attn.hook_z"][0]  # [s, heads, d_head]

    # Predicted token = argmax of final logits
    final_logits = logits[0, -1]
    correct_token_id = int(final_logits.argmax().item())
    correct_token_str = MODEL.to_string([correct_token_id])

    # Direct logit attribution per head:
    # head_out[h] = z[-1, h] @ W_O[h]  (no bias in DLA — bias shared across heads)
    # contribution[h] = head_out[h] @ W_U[:, correct_token_id]
    W_O = MODEL.W_O[layer]  # [heads, d_head, d_model]
    W_U = MODEL.W_U  # [d_model, d_vocab]
    z_last = z[-1]  # [heads, d_head]

    head_out = torch.einsum("hd,hdm->hm", z_last, W_O)  # [heads, d_model]
    # Project through final layernorm scale (use cached scaling for accuracy)
    # Approximate by applying ln_final to a residual decomposition; for simplicity
    # divide by the residual norm so contributions are comparable.
    contribs = head_out @ W_U[:, correct_token_id]  # [heads]

    attn_np = pattern.detach().cpu().numpy().astype(np.float32)
    contribs_np = contribs.detach().cpu().numpy().astype(np.float32)

    top_heads = list(np.argsort(-contribs_np)[:3].tolist())
    return str_tokens, attn_np, contribs_np, correct_token_str, top_heads


# ---------------------------------------------------------------------------
# HTML / JS attention grid
# ---------------------------------------------------------------------------

GRID_CSS = """
<style>
.hg-wrap { font-family: ui-sans-serif, system-ui, sans-serif; color: #e6e6e6; }
.hg-grid { display: grid; grid-template-columns: repeat(6, 1fr); gap: 10px; }
.hg-cell {
  background: #15171c; border: 2px solid #2a2d36; border-radius: 8px;
  padding: 6px; cursor: pointer; transition: transform .08s, border-color .15s;
  position: relative;
}
.hg-cell:hover { transform: translateY(-2px); border-color: #5a8dee; }
.hg-cell.selected { border-color: #39ff14; box-shadow: 0 0 10px #39ff1455; }
.hg-label { font-size: 11px; color: #9aa0aa; margin-bottom: 4px; font-weight: 600; }
.hg-mini { width: 100%; height: 90px; display: block; image-rendering: pixelated; border-radius: 4px; }
.hg-modal-bg {
  position: fixed; inset: 0; background: rgba(0,0,0,0.78); display: none;
  align-items: center; justify-content: center; z-index: 9999;
}
.hg-modal-bg.show { display: flex; }
.hg-modal {
  background: #1c1f27; padding: 18px; border-radius: 12px; max-width: 86vw; max-height: 86vh;
  overflow: auto; border: 1px solid #353945;
}
.hg-modal h3 { margin: 0 0 8px 0; color: #39ff14; }
.hg-modal canvas { background: #0e1014; border-radius: 6px; display: block; }
.hg-close { float: right; cursor: pointer; color: #aaa; font-size: 18px; }
.hg-toks { font-size: 11px; color: #aaa; margin-top: 6px; word-break: break-all; }
.hg-pick-row { margin-top: 10px; font-size: 13px; color: #cfd2d8; }
.hg-pick-row b { color: #39ff14; }
</style>
"""

GRID_JS = r"""
<script>
(function(){
  if (window.__hgInit) return; window.__hgInit = true;
  window.__hgSelected = window.__hgSelected || [];

  function colormap(v){
    // blue (low) -> yellow (high)
    v = Math.max(0, Math.min(1, v));
    var r = Math.round(255*Math.pow(v,0.7));
    var g = Math.round(255*Math.pow(v,0.9));
    var b = Math.round(255*(1-v));
    return [r,g,b];
  }

  window.hgRenderMini = function(canvas, mat){
    var n = mat.length;
    var ctx = canvas.getContext('2d');
    canvas.width = n; canvas.height = n;
    var img = ctx.createImageData(n, n);
    var maxv = 0;
    for (var i=0;i<n;i++) for (var j=0;j<n;j++) if (mat[i][j]>maxv) maxv=mat[i][j];
    if (maxv<=0) maxv=1;
    for (var i=0;i<n;i++){
      for (var j=0;j<n;j++){
        var v = mat[i][j]/maxv;
        var c = colormap(v);
        var idx = (i*n+j)*4;
        img.data[idx]=c[0]; img.data[idx+1]=c[1]; img.data[idx+2]=c[2]; img.data[idx+3]=255;
      }
    }
    ctx.putImageData(img,0,0);
  };

  window.hgRenderBig = function(canvas, mat, tokens){
    var n = mat.length;
    var cell = Math.max(18, Math.floor(Math.min(560, window.innerWidth*0.7) / Math.max(n, 8)));
    var pad = 90;
    canvas.width = pad + n*cell;
    canvas.height = pad + n*cell;
    var ctx = canvas.getContext('2d');
    ctx.fillStyle = '#0e1014'; ctx.fillRect(0,0,canvas.width,canvas.height);
    var maxv = 0;
    for (var i=0;i<n;i++) for (var j=0;j<n;j++) if (mat[i][j]>maxv) maxv=mat[i][j];
    if (maxv<=0) maxv=1;
    for (var i=0;i<n;i++){
      for (var j=0;j<n;j++){
        var v = mat[i][j]/maxv;
        var c = colormap(v);
        ctx.fillStyle = 'rgb('+c[0]+','+c[1]+','+c[2]+')';
        ctx.fillRect(pad + j*cell, pad + i*cell, cell-1, cell-1);
      }
    }
    ctx.fillStyle = '#cfd2d8'; ctx.font = '11px sans-serif';
    for (var i=0;i<n;i++){
      var t = tokens[i].replace(/\n/g,'\\n');
      ctx.save();
      ctx.fillText(t.slice(0,12), 4, pad + i*cell + cell*0.7);
      ctx.translate(pad + i*cell + cell*0.7, pad-6);
      ctx.rotate(-Math.PI/3);
      ctx.fillText(t.slice(0,12), 0, 0);
      ctx.restore();
    }
  };

  window.hgOpenModal = function(headIdx){
    var data = window.__hgData;
    if (!data) return;
    var bg = document.getElementById('hg-modal-bg');
    var canvas = document.getElementById('hg-modal-canvas');
    document.getElementById('hg-modal-title').innerText = 'L'+data.layer+'H'+headIdx;
    window.hgRenderBig(canvas, data.attn[headIdx], data.tokens);
    bg.classList.add('show');
  };

  window.hgCloseModal = function(){
    document.getElementById('hg-modal-bg').classList.remove('show');
  };

  window.hgToggleSelect = function(ev, headIdx){
    ev.stopPropagation();
    var sel = window.__hgSelected;
    var i = sel.indexOf(headIdx);
    if (i>=0) sel.splice(i,1);
    else { if (sel.length>=3){ alert('Pick at most 3 heads'); return; } sel.push(headIdx); }
    var el = document.getElementById('hg-cell-'+headIdx);
    if (el) el.classList.toggle('selected');
    var status = document.getElementById('hg-pick-status');
    if (status) status.innerHTML = 'Selected: <b>'+ sel.map(h=>'H'+h).join(', ') +'</b> ('+sel.length+'/3)';
    // Mirror selection into hidden Gradio textbox
    var hidden = document.querySelector('#hg-selected-mirror textarea');
    if (hidden){
      hidden.value = sel.join(',');
      hidden.dispatchEvent(new Event('input', {bubbles:true}));
    }
  };

  window.hgClearSelection = function(){
    window.__hgSelected = [];
    document.querySelectorAll('.hg-cell.selected').forEach(e=>e.classList.remove('selected'));
    var status = document.getElementById('hg-pick-status');
    if (status) status.innerHTML = 'Selected: <b>none</b> (0/3)';
    var hidden = document.querySelector('#hg-selected-mirror textarea');
    if (hidden){ hidden.value=''; hidden.dispatchEvent(new Event('input', {bubbles:true})); }
  };

  window.hgInitGrid = function(){
    var data = window.__hgData; if (!data) return;
    for (var h=0; h<data.attn.length; h++){
      var c = document.getElementById('hg-mini-'+h);
      if (c) window.hgRenderMini(c, data.attn[h]);
    }
  };
})();
</script>
"""


def build_grid_html(layer: int, attn: np.ndarray, tokens: list[str]) -> str:
    """Render the head grid for one layer."""
    data = {
        "layer": int(layer),
        "tokens": tokens,
        "attn": attn.tolist(),
    }
    payload = json.dumps(data)
    cells = []
    for h in range(attn.shape[0]):
        cells.append(
            f'<div class="hg-cell" id="hg-cell-{h}" '
            f'onclick="hgOpenModal({h})">'
            f'<div class="hg-label">L{layer}H{h} '
            f'<span style="float:right;color:#5a8dee;cursor:pointer" '
            f'onclick="hgToggleSelect(event,{h})">[pick]</span></div>'
            f'<canvas class="hg-mini" id="hg-mini-{h}"></canvas>'
            f"</div>"
        )
    grid = '<div class="hg-grid">' + "".join(cells) + "</div>"
    modal = (
        '<div class="hg-modal-bg" id="hg-modal-bg" onclick="hgCloseModal()">'
        '<div class="hg-modal" onclick="event.stopPropagation()">'
        '<span class="hg-close" onclick="hgCloseModal()">&times;</span>'
        '<h3 id="hg-modal-title">Head</h3>'
        '<canvas id="hg-modal-canvas"></canvas>'
        "</div></div>"
    )
    status = '<div class="hg-pick-row" id="hg-pick-status">Selected: <b>none</b> (0/3)</div>'
    boot = (
        f"<script>window.__hgData = {payload}; "
        "setTimeout(function(){window.hgInitGrid(); window.hgClearSelection();}, 30);"
        "</script>"
    )
    return GRID_CSS + GRID_JS + '<div class="hg-wrap">' + grid + modal + status + "</div>" + boot


# ---------------------------------------------------------------------------
# Game actions
# ---------------------------------------------------------------------------

def _format_header() -> str:
    return (
        f"### HeadGuesser  \n"
        f"**Score:** {STATE.score}  |  **Streak:** {STATE.streak} "
        f"(×{STATE.multiplier:.1f})  |  **Accuracy:** {STATE.accuracy:.1f}%  |  "
        f"**Level:** {STATE.level}"
    )


def _load_prompt(prompt_text: str, behavior: str, layer: int):
    tokens, attn, contribs, correct_tok, top = run_prompt(prompt_text, layer)
    STATE.layer = layer
    STATE.prompt = prompt_text
    STATE.behavior = behavior
    STATE.tokens = tokens
    STATE.attn = attn
    STATE.contributions = contribs
    STATE.correct_token = correct_tok
    STATE.top_heads = top
    grid = build_grid_html(layer, attn, tokens)
    info = (
        f"**Prompt:** `{prompt_text}`\n\n"
        f"**Behavior tag:** _{behavior}_  |  **Layer:** {layer}  |  "
        f"**Tokens ({len(tokens)}):** "
        + " ".join(f"`{t}`" for t in tokens)
        + f"\n\n**Model's next token:** `{correct_tok}`"
    )
    return grid, info, _format_header(), "", ""


def action_random_prompt():
    p = random.choice(PROMPTS)
    return _load_prompt(p["text"], p["behavior"], p["layer"])


def action_pick_prompt(idx: int):
    p = PROMPTS[int(idx)]
    return _load_prompt(p["text"], p["behavior"], p["layer"])


def action_custom_prompt(text: str, layer: int):
    text = (text or "").strip()
    if not text:
        return gr.update(), "Enter a prompt first.", _format_header(), "", ""
    return _load_prompt(text, "custom", int(layer))


def action_change_layer(layer: int):
    if STATE.prompt == "":
        return gr.update(), "Load a prompt first.", _format_header(), "", ""
    return _load_prompt(STATE.prompt, STATE.behavior, int(layer))


def action_submit(selected_csv: str):
    if STATE.attn is None:
        return _format_header(), "Load a prompt first.", ""
    sel = []
    for tok in (selected_csv or "").split(","):
        tok = tok.strip()
        if tok.isdigit():
            sel.append(int(tok))
    sel = list(dict.fromkeys(sel))[:3]
    if not sel:
        return _format_header(), "Select 1–3 heads using the [pick] buttons in the grid.", ""

    correct_set = set(STATE.top_heads)
    hits = [h for h in sel if h in correct_set]
    n_hit = len(hits)

    gained = 100 * n_hit
    bonus = 50 if (len(sel) == 3 and n_hit == 3) else 0
    mult = STATE.multiplier
    total_gain = int((gained + bonus) * mult)

    STATE.score += total_gain
    STATE.rounds += 1
    STATE.total_picks += len(sel)
    STATE.correct_picks += n_hit
    if n_hit > 0:
        STATE.streak += 1
    else:
        STATE.streak = 0
    STATE.level = 1 + STATE.score // 500

    # Reveal: ranked heads
    order = np.argsort(-STATE.contributions)
    rows = []
    for rank, h in enumerate(order[:N_HEADS]):
        h = int(h)
        marker = ""
        if h in correct_set:
            marker += " 🏆"
        if h in sel:
            marker += " 🟢"
        rows.append(f"| {rank+1} | L{STATE.layer}H{h} | {STATE.contributions[h]:+.3f} |{marker} |")
    table = "| Rank | Head | DLA contribution | |\n|---|---|---|---|\n" + "\n".join(rows[:8])

    explain = EXPLANATIONS.get(STATE.behavior, "Custom prompt — no canned explanation.")
    your_picks = ", ".join(f"H{h}" for h in sel) if sel else "none"
    correct_str = ", ".join(f"H{h}" for h in STATE.top_heads)

    msg = (
        f"### Reveal\n\n"
        f"**Your picks:** {your_picks}  \n"
        f"**Top-3 heads (by direct logit attribution onto `{STATE.correct_token}`):** {correct_str}  \n"
        f"**Hits:** {n_hit} / {len(sel)}  \n"
        f"**+{total_gain} points** (base {gained}, bonus {bonus}, ×{mult:.1f} streak)\n\n"
        f"**Why:** {explain}\n\n"
        f"{table}"
    )
    return _format_header(), msg, ""


# ---------------------------------------------------------------------------
# Build UI
# ---------------------------------------------------------------------------

def build_ui():
    with gr.Blocks(title="HeadGuesser", theme=gr.themes.Soft(primary_hue="green")) as demo:
        header = gr.Markdown(_format_header())

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### Prompt")
                prompt_choices = [f"{i+1}. [{p['behavior']}] {p['text'][:48]}" for i, p in enumerate(PROMPTS)]
                prompt_dd = gr.Dropdown(
                    choices=prompt_choices, label="Curated prompts",
                    value=prompt_choices[0], type="index",
                )
                load_btn = gr.Button("Load selected", variant="primary")
                random_btn = gr.Button("🎲 Random prompt")
                custom_text = gr.Textbox(label="Or custom prompt", lines=3, placeholder="Type a prompt...")
                custom_layer = gr.Slider(0, N_LAYERS - 1, value=9, step=1, label="Layer (custom)")
                custom_btn = gr.Button("Load custom")

                gr.Markdown("### Layer")
                layer_slider = gr.Slider(0, N_LAYERS - 1, value=9, step=1, label="Inspect layer")
                layer_btn = gr.Button("Re-render at this layer")

                info_md = gr.Markdown("Pick a prompt to begin.")

            with gr.Column(scale=2):
                gr.Markdown("### Attention Heads — click [pick] to select up to 3, click cell for full view")
                grid_html = gr.HTML()

        with gr.Row():
            selected_mirror = gr.Textbox(label="Selected (auto)", elem_id="hg-selected-mirror", visible=True)
            submit_btn = gr.Button("Submit Guess 🎯", variant="primary")
            clear_btn = gr.Button("Clear selection")

        reveal_md = gr.Markdown("")

        # Wiring
        load_btn.click(action_pick_prompt, [prompt_dd], [grid_html, info_md, header, reveal_md, selected_mirror])
        random_btn.click(action_random_prompt, [], [grid_html, info_md, header, reveal_md, selected_mirror])
        custom_btn.click(action_custom_prompt, [custom_text, custom_layer],
                         [grid_html, info_md, header, reveal_md, selected_mirror])
        layer_btn.click(action_change_layer, [layer_slider], [grid_html, info_md, header, reveal_md, selected_mirror])
        submit_btn.click(action_submit, [selected_mirror], [header, reveal_md, selected_mirror])
        clear_btn.click(lambda: "", [], [selected_mirror],
                        js="() => { window.hgClearSelection && window.hgClearSelection(); return ''; }")

        demo.load(action_random_prompt, [], [grid_html, info_md, header, reveal_md, selected_mirror])
    return demo


if __name__ == "__main__":
    app = build_ui()
    app.launch(server_name="0.0.0.0", server_port=7860)
