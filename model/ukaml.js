/* UK AML in the browser (story 12, UK-WEB-02).

The same steps as the laptop version, written again in JavaScript so that the
model runs inside the visitor's own browser. There is no server: no question
leaves the visitor's device.

  word_pieces.py  ->  WordPieces below (cuts a question into piece numbers)
  topic.py        ->  firstReply below (the topic check before the model)
  model.py        ->  Model below (the 6 layers, the same sums)
  answering.py    ->  answer below (top guess each time, 300 characters at most)

The learned numbers come from export_site.py, which writes them from the round
model's best.pt without changing them. The same-answer check (story 12) asks
every check and final question here and on the laptop, and the answers must be
word for word the same.
*/
(function (root) {
  "use strict";

  // ---------- word pieces (word_pieces.py) ----------
  const SPLIT = / ?[A-Za-z]+| ?[0-9]+| ?[^A-Za-z0-9\s]+|\s+/g;

  class WordPieces {
    constructor(data) {
      this.end = data.end_piece;
      this.pieces = [this.end, ...data.characters, ...data.joins.map(([a, b]) => a + b)];
      this.number = new Map(this.pieces.map((p, i) => [p, i]));
      this.rank = new Map(data.joins.map(([a, b], i) => [a + "\u0000" + b, i]));
      this.known = new Set(data.characters);
      this.cache = new Map();
    }
    get endNumber() { return this.number.get(this.end); }
    unknownCharacters(text) {
      const bad = new Set([...text].filter(c => !this.known.has(c)));
      return [...bad].sort((a, b) => a.codePointAt(0) - b.codePointAt(0));
    }
    cutWord(word) {
      if (this.cache.has(word)) return this.cache.get(word);
      const parts = [...word];
      while (parts.length > 1) {
        // the earliest join that fits, exactly as the list was learned
        let best = 0, bestRank = Infinity;
        for (let i = 0; i < parts.length - 1; i++) {
          const r = this.rank.get(parts[i] + "\u0000" + parts[i + 1]);
          if (r !== undefined && r < bestRank) { best = i; bestRank = r; }
        }
        if (bestRank === Infinity) break;
        parts.splice(best, 2, parts[best] + parts[best + 1]);
      }
      const numbers = parts.map(p => this.number.get(p));
      this.cache.set(word, numbers);
      return numbers;
    }
    encode(text) {
      const out = [];
      for (const word of text.match(SPLIT) || []) out.push(...this.cutWord(word));
      return out;
    }
    decode(numbers) {
      const end = this.endNumber;
      return numbers.filter(n => n !== end).map(n => this.pieces[n]).join("");
    }
  }

  // ---------- topic check (topic.py) ----------
  const FIXED_REPLY = "I only cover the core anti-money laundering duties of a UK firm, such as customer due " +
    "diligence and suspicious activity reports. Please ask about one of those.";
  const EMPTY = "Please type a question.";
  const TOO_LONG = "Please make your question shorter: at most 200 characters.";

  function wordsOf(text) { return text.toLowerCase().match(/[a-z]+/g) || []; }

  function firstReply(question, topicWords, wp) {
    const q = (question || "").trim();
    if (!q) return [EMPTY, "empty"];
    if ([...q].length > 200) return [TOO_LONG, "too long"];
    const bad = wp.unknownCharacters(q);
    if (bad.length) return ["Please leave out these characters, which UK AML does not know: " + bad.join(" "), "unknown characters"];
    if (!wordsOf(q).some(w => topicWords.has(w))) return [FIXED_REPLY, "off topic"];
    return [null, "on topic"];
  }

  // ---------- the model (model.py) ----------
  // erf is needed for GELU, the same curve PyTorch uses (exact, not the quick tanh version).
  function erf(x) {
    const sign = x < 0 ? -1 : 1;
    x = Math.abs(x);
    if (x < 2.5) {
      let term = x, sum = x;
      const x2 = x * x;
      for (let n = 1; n < 80; n++) {
        term *= -x2 / n;
        const t = term / (2 * n + 1);
        sum += t;
        if (Math.abs(t) < 1e-17) break;
      }
      return sign * sum * 1.1283791670955126;      // 2 / sqrt(pi)
    }
    let f = x;                                      // continued fraction for the far tail
    for (let n = 60; n >= 1; n--) f = x + (n / 2) / f;
    return sign * (1 - Math.exp(-x * x) / (1.7724538509055160 * f));
  }
  function gelu(x) { return 0.5 * x * (1 + erf(x / Math.SQRT2)); }

  class Model {
    // shape: {pieces, width, layers, heads, context}; tensors: name -> Float32Array
    constructor(shape, tensors) {
      Object.assign(this, shape);
      this.t = tensors;
      const W = this.width;
      this.keys = Array.from({length: this.layers}, () => new Float32Array(this.context * W));
      this.values = Array.from({length: this.layers}, () => new Float32Array(this.context * W));
      this.x = new Float32Array(W); this.h = new Float32Array(W);
      this.qkv = new Float32Array(3 * W); this.att = new Float32Array(W);
      this.big = new Float32Array(4 * W); this.tmp = new Float32Array(W);
      this.w = new Float64Array(this.context);
    }
    static linear(out, x, weight, bias, nOut, nIn) {   // out = weight * x + bias
      for (let o = 0; o < nOut; o++) {
        let s = bias ? bias[o] : 0;
        const row = o * nIn;
        for (let i = 0; i < nIn; i++) s += weight[row + i] * x[i];
        out[o] = s;
      }
    }
    static norm(out, x, weight, bias) {               // LayerNorm, eps 1e-5
      const n = x.length;
      let mean = 0; for (let i = 0; i < n; i++) mean += x[i]; mean /= n;
      let v = 0; for (let i = 0; i < n; i++) { const d = x[i] - mean; v += d * d; } v /= n;
      const r = 1 / Math.sqrt(v + 1e-5);
      for (let i = 0; i < n; i++) out[i] = (x[i] - mean) * r * weight[i] + bias[i];
    }
    // Runs one piece at position pos (0-based); pieces before it must already be in the cache.
    step(piece, pos, wantScores) {
      const W = this.width, H = this.heads, D = W / H, t = this.t, x = this.x, h = this.h;
      const pr = t["piece_rows.weight"], ps = t["position_rows.weight"];
      for (let i = 0; i < W; i++) x[i] = pr[piece * W + i] + ps[pos * W + i];
      const scale = 1 / Math.sqrt(D);
      for (let l = 0; l < this.layers; l++) {
        const p = "layers." + l + ".";
        Model.norm(h, x, t[p + "norm1.weight"], t[p + "norm1.bias"]);
        Model.linear(this.qkv, h, t[p + "attention.make_qkv.weight"], t[p + "attention.make_qkv.bias"], 3 * W, W);
        const K = this.keys[l], V = this.values[l];
        for (let i = 0; i < W; i++) { K[pos * W + i] = this.qkv[W + i]; V[pos * W + i] = this.qkv[2 * W + i]; }
        for (let hd = 0; hd < H; hd++) {
          const off = hd * D;
          let most = -Infinity;
          for (let j = 0; j <= pos; j++) {
            let s = 0;
            for (let d = 0; d < D; d++) s += this.qkv[off + d] * K[j * W + off + d];
            s = Math.fround(s * scale);
            this.w[j] = s; if (s > most) most = s;
          }
          let total = 0;
          for (let j = 0; j <= pos; j++) { this.w[j] = Math.exp(this.w[j] - most); total += this.w[j]; }
          for (let d = 0; d < D; d++) {
            let s = 0;
            for (let j = 0; j <= pos; j++) s += (this.w[j] / total) * V[j * W + off + d];
            this.att[off + d] = s;
          }
        }
        Model.linear(this.tmp, this.att, t[p + "attention.combine.weight"], t[p + "attention.combine.bias"], W, W);
        for (let i = 0; i < W; i++) x[i] += this.tmp[i];
        Model.norm(h, x, t[p + "norm2.weight"], t[p + "norm2.bias"]);
        Model.linear(this.big, h, t[p + "feed_forward.grow.weight"], t[p + "feed_forward.grow.bias"], 4 * W, W);
        for (let i = 0; i < 4 * W; i++) this.big[i] = gelu(this.big[i]);
        Model.linear(this.tmp, this.big, t[p + "feed_forward.shrink.weight"], t[p + "feed_forward.shrink.bias"], W, 4 * W);
        for (let i = 0; i < W; i++) x[i] += this.tmp[i];
      }
      if (!wantScores) return null;
      Model.norm(h, x, t["final_norm.weight"], t["final_norm.bias"]);
      const scores = new Float32Array(this.pieces);
      Model.linear(scores, h, pr, null, this.pieces, W);   // the same table in and out
      return scores;
    }
    // Scores for the next piece after the last context pieces of numbers (like model(window) in PyTorch).
    // done = how many pieces of the same window are already in the cache.
    next(numbers, done) {
      const win = numbers.slice(-this.context);
      if (numbers.length > this.context) done = 0;   // the window has moved: start it again
      let scores = null;
      for (let pos = done; pos < win.length; pos++) scores = this.step(win[pos], pos, pos === win.length - 1);
      return scores;
    }
  }

  function argmax(a) {
    let best = 0;
    for (let i = 1; i < a.length; i++) if (a[i] > a[best]) best = i;
    return best;
  }

  // ---------- answering (answering.py) ----------
  const MOST_CHARACTERS = 300;

  function answer(model, wp, question) {
    const numbers = wp.encode("Question: " + question.trim() + "\nAnswer:");
    const start = numbers.length;
    let text = "", done = 0;
    for (let k = 0; k < MOST_CHARACTERS; k++) {
      const scores = model.next(numbers, done);
      done = Math.min(numbers.length, model.context);
      const nxt = argmax(scores);
      if (nxt === wp.endNumber) break;
      numbers.push(nxt);
      text = wp.decode(numbers.slice(start));
      if ([...text].length >= MOST_CHARACTERS || text.includes("\nQuestion:")) break;
    }
    text = text.split("\nQuestion:")[0].trim();
    if ([...text].length > MOST_CHARACTERS) {
      text = [...text].slice(0, MOST_CHARACTERS).join("");
      if (text.includes(".")) text = text.slice(0, text.lastIndexOf(".") + 1);
    }
    return text;
  }

  // ---------- loading the files export_site.py wrote ----------
  function fromFiles(manifest, buffer, piecesData, topicData) {
    const tensors = {};
    for (const [name, offset, length] of manifest.tensors) tensors[name] = new Float32Array(buffer, offset * 4, length);
    const wp = new WordPieces(piecesData);
    const model = new Model(manifest.shape, tensors);
    const topicWords = new Set(topicData.words);
    return {
      wp, model,
      ask(question) {
        const [message, why] = firstReply(question, topicWords, wp);
        if (message) return {reply: message, kind: why};
        return {reply: answer(model, wp, question.trim()), kind: "model"};
      },
    };
  }

  async function loadFrom(base) {
    const get = async (name, kind) => {
      const r = await fetch(base + name);
      if (!r.ok) throw new Error(name + " " + r.status);
      return kind === "bin" ? r.arrayBuffer() : r.json();
    };
    const [manifest, buffer, pieces, topic] = await Promise.all([
      get("model.json"), get("model.bin", "bin"), get("word-pieces.json"), get("topic-words.json")]);
    return fromFiles(manifest, buffer, pieces, topic);
  }

  const api = {WordPieces, Model, firstReply, answer, fromFiles, loadFrom, erf};
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.UKAML = api;
})(this);
