"use strict";
const $ = id => document.getElementById(id);
const NS = "http://www.w3.org/2000/svg";
const models = {
  river: {title:"River", creator:"GPT 6.3 Astra", detail:"600,000 parameters · Words", compact:"600K · Word model"},
  poet: {title:"Poet", creator:"Claude Opus 5.6", detail:"598,400 parameters · Characters", compact:"598.4K · Character model"}
};
const starters = ["At night","The last train","I hear","My father","The wind","In the garden",
  "After the rain","I dream","The light goes","A cup of","In my hand","We carry",
  "The last boat","Before dawn","I remember","All winter","The door","The first snow"];
const turns = [];
let current = 0, busy = false, report, round = 0, suggestion = 0;

function node(tag, cls, text) {
  const el=document.createElement(tag);
  if(cls)el.className=cls;
  if(text!==undefined)el.textContent=text;
  return el;
}
function icon(name) {
  const svg=document.createElementNS(NS,"svg"), use=document.createElementNS(NS,"use");
  use.setAttribute("href","#"+name);
  svg.setAttribute("aria-hidden","true");
  svg.append(use);
  return svg;
}
function button(label,image,fn) {
  const b=node("button","quiet");
  b.type="button";
  b.append(icon(image),node("span","",label));
  b.onclick=fn;
  return b;
}
function promptInput(text) {
  $("opening").value=text;
  $("message").textContent="";
  $("opening").focus({preventScroll:true});
  $("composer").scrollIntoView({block:"center"});
}
async function copyText(b, el, text) {
  const caption=b.querySelector("span");
  try {
    await navigator.clipboard.writeText(text);
    caption.textContent="Copied";
    setTimeout(()=>caption.textContent="Copy",1600);
  } catch {
    el.hidden=false;
    const range=document.createRange(),selection=window.getSelection();
    range.selectNodeContents(el);
    selection.removeAllRanges();
    selection.addRange(range);
    caption.textContent="Selected for copying";
    setTimeout(()=>caption.textContent="Copy",2400);
  }
}
function lastLine(text) {
  let end=text.trim().split("\n").pop().trim();
  while(end.length>120 || (end.match(/[a-z]+(?:'[a-z]+)*|[^\s]/gi)||[]).length>32) {
    end=end.slice(Math.max(1,end.indexOf(" ")+1));
  }
  return end;
}
function modelName(model,tag) {
  const {title,creator}=models[model];
  const label=node(tag,"modelName",title);
  label.append(" ",node("small","byline","by "+creator));
  return label;
}
function poemCard(model, text, opening, grade, passing=false) {
  const card=node("article","card "+model), head=node("div","cardhead");
  head.append($(model+"Scene").content.cloneNode(true),modelName(model,"h2"),
              node("p","full",models[model].detail),node("p","compact",models[model].compact));
  const verse=node("div","verse");
  card.append(head,verse);
  if(text===null) {
    verse.append(node("span","waiting","Writing…"));
    return card;
  }
  if(passing && opening && text.endsWith(opening)) {
    verse.append(document.createTextNode(text.slice(0,-opening.length)),node("span","opening",opening));
  } else if(text.startsWith(opening)) {
    verse.append(node("span","opening",opening),document.createTextNode(text.slice(opening.length)));
  } else verse.textContent=text;
  if(grade) {
    const rating=node("div","rating");
    rating.append(node("b","",grade.score+" / 7"),node("p","",grade.note));
    card.append(rating);
  } else {
    const actions=node("div","cardfoot");
    const copy=button("Copy","copy",()=>copyText(copy,verse,text));
    const end=lastLine(text);
    const other=model==="river"?"poet":"river";
    const pass=button("Pass to "+models[other].title,"send",()=>{
      compose(end,{...preferences(),target:other},{model,text});
      $("turns").scrollIntoView({block:"start"});
    });
    pass.title="Send the final line to "+models[other].title;
    const more=button("Continue","pen",()=>promptInput(end));
    more.title="Use the last line as a new opening";
    pass.disabled=busy||!end;
    more.disabled=busy||!end;
    actions.append(copy,pass,more);
    card.append(actions);
  }
  return card;
}
function renderPoems(prompt,replies,source) {
  const cards=Object.keys(replies).map(m=>poemCard(m,replies[m],prompt));
  if(source) cards.unshift(poemCard(source.model,source.text,prompt,null,true));
  $("livePoems").classList.toggle("single",cards.length===1);
  $("livePoems").replaceChildren(...cards);
}
function speaker(item) {
  return item.example?"Example":item.source?"From "+models[item.source.model].title:"Your line";
}
function showTurn(index) {
  if(!turns.length) return;
  $("turns").hidden=false;
  current=Math.max(0,Math.min(index,turns.length-1));
  const item=turns[current];
  $("kind").textContent=speaker(item);
  $("currentLine").textContent="“"+item.prompt+"”";
  $("currentLine").title=item.prompt;
  $("turnnav").hidden=turns.length<2;
  $("turncount").textContent=(current+1)+" / "+turns.length;
  $("older").disabled=busy||!current;
  $("newer").disabled=busy||current===turns.length-1;
  renderPoems(item.prompt,item.replies,item.source);
}
function showHistory() {
  const text=[];
  $("past").replaceChildren();
  turns.forEach((item,i)=>{
    const row=node("button","pastTurn");
    const names=Object.keys(item.replies).map(m=>models[m].title).join(" and ");
    row.append(node("span","kicker",(i+1)+" · "+speaker(item)+" → "+names),
               node("span","pastLine",item.prompt));
    if(current===i)row.setAttribute("aria-current","true");
    row.onclick=()=>{$("history").close();showTurn(i);$("turns").scrollIntoView({block:"start"})};
    $("past").prepend(row);
    if(!item.example) {
      text.push(speaker(item)+"\n"+item.prompt);
      for(const [m,poem] of Object.entries(item.replies))text.push(models[m].title+"\n"+poem);
    }
  });
  $("plainText").hidden=true;
  $("plainText").textContent=text.join("\n\n");
  $("transcript").onclick=()=>copyText($("transcript"),$("plainText"),$("plainText").textContent);
  dialog("history");
  $("past").scrollTop=0;
}
function preferences() {
  return {target:$("target").value, warmth:Number($("heat").value), lines:Number($("length").value)};
}
function pending(enabled) {
  busy=enabled;
  for(const key of ["submit","redo","older","newer","turncount","shuffleBtn","target","length","heat","reset"]) {
    $(key).disabled=enabled;
  }
  document.querySelectorAll(".chip").forEach(el=>el.disabled=enabled);
  $("livePoems").setAttribute("aria-busy",String(enabled));
}
function health(online) {
  $("health").className=online?"online":"offline";
  $("health").lastElementChild.textContent=online?"Both models online":"Models unavailable";
}
async function compose(prompt, prefs, source=null) {
  if(busy)return;
  prompt=prompt.trim();
  if(!prompt){$("opening").focus();return;}
  $("message").textContent="";
  const original=$("opening").value;
  pending(true);
  $("turns").hidden=false;
  $("kind").textContent=speaker({source});
  $("currentLine").textContent="“"+prompt+"”";
  const list=prefs.target==="both"?Object.keys(models):[prefs.target];
  renderPoems(prompt,Object.fromEntries(list.map(m=>[m,null])),source);
  const controller=new AbortController();
  const timeout=setTimeout(()=>controller.abort(),30000);
  try {
    const response=await fetch("/api/compose",{method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({prompt,...prefs}),signal:controller.signal});
    const result=await response.json();
    if(!response.ok) {
      $("message").textContent=result.error||"Please try again in a moment.";
      return;
    }
    health(true);
    turns.push({...result,source});
    if(turns.length>30)turns.shift();
    current=turns.length-1;
    if(!source && $("opening").value===original && original.trim()===prompt)$("opening").value="";
  } catch {
    health(false);
    $("message").textContent="The models took too long to answer. Try again in a moment.";
  } finally {
    clearTimeout(timeout);
    pending(false);
    if(turns.length)showTurn(current);
    else $("turns").hidden=true;
  }
}
function scorebar(model, avg) {
  const bar=node("div","bar "+model);
  const svg=document.createElementNS(NS,"svg");
  svg.setAttribute("viewBox","0 0 350 11");
  svg.setAttribute("preserveAspectRatio","none");
  for(const [cls,w] of [["track",350],["value",avg*50]]) {
    const r=document.createElementNS(NS,"rect");
    for(const [k,v] of Object.entries({class:cls,width:w,height:11,rx:5.5}))r.setAttribute(k,String(v));
    svg.append(r);
  }
  const score=node("span","",avg.toFixed(1));
  score.append(node("small",""," / 7"));
  bar.append(modelName(model,"span"),svg,score);
  return bar;
}
function selectRound(i) {
  round=i;
  const r=report.rounds[round];
  Array.from($("rounds").children).forEach((el,j)=>el.setAttribute("aria-current",String(i===j)));
  $("roundNumber").textContent="Round "+(i+1)+" of 10";
  $("roundTitle").textContent="“"+r.prompt+"”";
  $("ratedPoems").replaceChildren(...Object.keys(models).map(m=>poemCard(m,r[m].text,r.prompt,r[m])));
  $("seed").textContent="Seed "+r.seed;
}
function initScores() {
  const s=report.scores;
  $("summary").textContent="River won "+report.wins.river+" of 10 rounds";
  $("bars").setAttribute("aria-label","Average score out of 7. "+Object.keys(models).map(
    m=>models[m].title+" by "+models[m].creator+", "+s[m]).join(". ")+".");
  $("bars").replaceChildren(scorebar("river",s.river),scorebar("poet",s.poet));
  report.rounds.forEach((r,i)=>{
    const b=node("button","",String(i+1).padStart(2,"0"));
    b.type="button";b.title=r.prompt;
    b.setAttribute("aria-label","Round "+(i+1)+", "+r.prompt);
    b.onclick=()=>{selectRound(i);history.replaceState(null,"","#scores/"+(i+1))};
    $("rounds").append(b);
  });
  selectRound(roundIndex());
}
function roundIndex() {
  const match=location.hash.match(/^#scores\/([1-9]|10)$/);
  return match?Number(match[1])-1:round;
}
function route() {
  const scores=location.hash==="#scores"||location.hash.startsWith("#scores/");
  if(scores&&report)selectRound(roundIndex());
  $("workspace").hidden=scores;
  $("scorecard").hidden=!scores;
  $(scores?"goWrite":"goScores").removeAttribute("aria-current");
  $(scores?"goScores":"goWrite").setAttribute("aria-current","page");
  window.scrollTo(0,0);
}
function dialog(id) {
  $(id).showModal();
  $(id).onclick=e=>{
    if(e.target!==$(id))return;
    const r=e.target.getBoundingClientRect();
    if(e.clientX<r.left||e.clientX>r.right||e.clientY<r.top||e.clientY>r.bottom)e.target.close();
  };
}
$("composer").onsubmit=e=>{e.preventDefault();compose($("opening").value,preferences())};
$("redo").onclick=()=>{
  const t=turns[current];
  if(!t)return;
  const prefs=preferences();
  if(t.source)prefs.target=Object.keys(t.replies)[0];
  compose(t.prompt,prefs,t.source);
};
$("turncount").onclick=showHistory;
$("older").onclick=()=>showTurn(current-1);
$("newer").onclick=()=>showTurn(current+1);
$("prefsToggle").onclick=()=>{
  $("prefs").hidden=!$("prefs").hidden;
  $("prefsToggle").setAttribute("aria-expanded",String(!$("prefs").hidden));
};
$("heat").oninput=()=>$("heatValue").value=Number($("heat").value).toFixed(1)+"×";
$("reset").onclick=()=>{
  $("target").value="both";$("length").value="4";$("heat").value=1;$("heat").oninput();
};
$("shuffleBtn").onclick=()=>{
  suggestion=(suggestion+3)%starters.length;
  document.querySelectorAll(".chip").forEach((el,j)=>el.textContent=starters[suggestion+j]);
};
document.querySelectorAll(".chip").forEach(el=>{
  el.onclick=()=>{$("opening").value=el.textContent;compose(el.textContent,preferences())};
});
$("aboutOpen").onclick=()=>dialog("about");
$("methodOpen").onclick=()=>dialog("method");
$("tryRound").onclick=()=>{
  if(!report)return;
  location.hash="write";route();
  $("reset").click();
  promptInput(report.rounds[round].prompt);
};
window.addEventListener("hashchange",route);
route();
fetch("/healthz").then(res=>res.json()).then(data=>health(data.online)).catch(()=>health(false));
fetch("/results.json").then(res=>res.json()).then(data=>{
  report=data;initScores();
  if(!turns.length && !busy) {
    const first=data.rounds[0];
    turns.push({example:true, prompt:first.prompt,seed:first.seed,
      replies:{river:first.river.text,poet:first.poet.text}});
    showTurn(0);
  }
}).catch(()=>{
  $("summary").textContent="Could not load scores. Reload to try again.";
  $("tryRound").disabled=true;
  if(!turns.length)$("turns").hidden=true;
});
