// Portable, one-token-at-a-time inference for the same trained PyTorch weights.
function riverEngine(data) {
  const { width: D, heads: H, inner, layers, vocab } = data;
  const K = D / H;
  const weights = {};
  for (const [name, encoded] of Object.entries(data.weights)) {
    const s = atob(encoded), bytes = new Uint8Array(s.length);
    for (let i = 0; i < bytes.length; i++) bytes[i] = s.charCodeAt(i);
    weights[name] = new Float32Array(bytes.buffer);
  }
  const embedding = weights["word.weight"];
  const seen = new Set(data.seen);
  const rope = Array.from({length: 128}, (_, t) => Array.from({length: K/2}, (_, i) => {
    const angle = Math.fround(t * Math.fround(10000 ** (-2*i/K)));
    return [Math.fround(Math.cos(angle)), Math.fround(Math.sin(angle))];
  }));

  function norm(x, name) {
    const scale = weights[name+".weight"], bias = weights[name+".bias"];
    let mu = 0, variance = 0;
    for (let i = 0; i < D; ++i) mu += x[i];
    mu /= D;
    for (let i = 0; i < D; ++i) variance += (x[i]-mu)**2;
    const gain = 1/Math.sqrt(variance/D + 1e-5), y = new Float32Array(D);
    for (let i = 0; i < D; ++i) y[i] = (x[i]-mu)*gain*scale[i] + (bias ? bias[i] : 0);
    return y;
  }

  function linear(x, w) {
    const m = x.length, y = new Float32Array(w.length/m);
    for (let i = 0, k = 0; i < y.length; ++i) {
      let sum = 0;
      for (let j = 0; j < m; ++j) sum += x[j]*w[k++];
      y[i] = sum;
    }
    return y;
  }

  function rotate(x, t) {
    for (let h=0; h<D; h+=K) {
      for (let i=0; i<K/2; i++) {
        const a=x[h+i], b=x[h+i+K/2], [c,s]=rope[t][i];
        x[h+i]=a*c-b*s;
        x[h+i+K/2]=a*s+b*c;
      }
    }
  }

  function attention(qkv, keys, values) {
    const q = qkv.subarray(0,D), k = qkv.subarray(D,2*D);
    rotate(q, keys.length);
    rotate(k, keys.length);
    keys.push(k);
    values.push(qkv.subarray(2*D));
    const mix = new Float32Array(D), scores = new Float64Array(keys.length);
    for (let h=0; h<D; h+=K) {
      let peak = -Infinity, total = 0;
      for (let t=0; t<keys.length; t++) {
        let v = 0;
        for (let j=h; j<h+K; j++) v += q[j]*keys[t][j];
        scores[t] = v/Math.sqrt(K);
        peak = Math.max(peak,scores[t]);
      }
      for (let t=0; t<scores.length; t++) total += (scores[t] = Math.exp(scores[t]-peak));
      for (let t=0; t<scores.length; t++) {
        const factor = scores[t]/total;
        for (let j=h; j<h+K; j++) mix[j] += factor*values[t][j];
      }
    }
    return mix;
  }

  function gelu(x) {
    // Smooth GELU with the Abramowitz and Stegun approximation to erf.
    const z = x / Math.SQRT2, t = 1/(1+0.3275911*Math.abs(z));
    const tail = (((((1.061405429*t-1.453152027)*t)+1.421413741)*t-0.284496736)*t+0.254829592)*t;
    return 0.5*x*(1+Math.sign(z)*(1-tail*Math.exp(-z*z)));
  }

  function start() {
    const cache = Array.from({length: layers}, () => ({k:[], v:[]}));
    return function step(id) {
      const x = norm(embedding.subarray(id*D,id*D+D), "start");
      for (let b=0; b<layers; b++) {
        const prefix = "blocks."+b+".";
        const qkv = linear(norm(x,prefix+"norm1"), weights[prefix+"qkv.weight"]);
        const ctx = attention(qkv, cache[b].k, cache[b].v);
        const residual = linear(ctx,weights[prefix+"out.weight"]);
        for (let i=0; i<D; ++i) x[i] += residual[i];
        const ff = linear(norm(x,prefix+"norm2"),weights[prefix+"ff.0.weight"]);
        for (let i=0; i<inner; i++) ff[i] = gelu(ff[i]);
        const out = linear(ff,weights[prefix+"ff.2.weight"]);
        for (let i=0; i<D; ++i) x[i] += out[i];
      }
      return linear(norm(x,"end"),embedding);
    };
  }

  function uniform(seed) {
    let a = seed >>> 0;
    return () => {
      a = (a + 0x6D2B79F5) >>> 0;
      let x = Math.imul(a ^ (a >>> 15), a | 1);
      x ^= x + Math.imul(x ^ (x >>> 7), x | 61);
      return ((x ^ (x >>> 14)) >>> 0) / 4294967296;
    };
  }

  const nl = vocab.indexOf("\n");
  function sample(logits, ids, temp, top, value) {
    const last = ids.at(-1), skip = ids.length>2 && (last !== nl || ids.at(-2) === nl);
    const order = [];
    if (ids.length > 2) order.push(1);
    for (let i=data.first; i<vocab.length; i++) {
      if ((skip && i===last) || (ids.length===2 && i===nl)) continue;
      order.push(i);
    }
    order.sort((a,b) => logits[b]-logits[a]);
    const high = logits[order[0]];
    const p = order.map(i => Math.exp((logits[i]-high)/temp));
    const threshold = p.reduce((a,b)=>a+b,0)*top;
    let mass = 0;
    for (const n of p) {mass += n; if (mass>=threshold) break;}
    let target = value*mass;
    for (let i=0; i<p.length; i++) if ((target -= p[i])<=0) return order[i];
    return order.at(-1);
  }

  async function write({seed, part, short=true, temperature=0.88, top=0.94}) {
    const random = uniform(seed);
    for (let attempt=0; attempt<16; attempt++) {
      const step = start(), ids = [part+2, short ? 11 : 0];
      step(ids[0]);
      for (let i=0; i<96; i++) {
        const id = sample(step(ids.at(-1)), ids, temperature, top, random());
        if (id===1) break;
        ids.push(id);
      }
      const text = ids.slice(2).map(i=>vocab[i]).join(" ")
        .replace(/ +([.,?!])/g,"$1").replace(/ *\n */g,"\n").trim();
      if (!text) continue;
      if (globalThis.crypto?.subtle) {
        const hash = await crypto.subtle.digest("SHA-256",new TextEncoder().encode(text));
        const key = Array.from(new Uint8Array(hash,0,8), b=>b.toString(16).padStart(2,"0")).join("");
        if (seen.has(key)) continue;
      }
      return text;
    }
    throw new Error("Try another seed or a warmer temperature.");
  }
  return {start,write};
}
