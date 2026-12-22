'use strict';
const data=JSON.parse(document.getElementById('data').textContent);
const $=key=>document.getElementById(key);
const s=data.summary.conditions;
const labels={
 river:'River · short form',poet:'Poet · selected checkpoint',river_book:'River · book only',river_free:'River · free verse',
 river_raw:'River · raw short form',river_book_raw:'River · raw book only',poet_final:'Poet · final checkpoint',
 poet_replay:'Poet · trainer rerun',poet_lamp:'Poet · “The Lamp” header',poet_noheader:'Poet · no header',
 poet_boundary:'Poet · space after opening',poet_050:'Poet · temperature 0.5',poet_060:'Poet · temperature 0.6',
 poet_090:'Poet · temperature 0.9',poet_title:'Poet · prompt as title',
 opus_41:'Opus book · seed 41',opus_forms_41:'Opus + forms · seed 41',
 astra_41:'Astra book · seed 41',astra_forms_41:'Astra + forms · seed 41',
 opus_97:'Opus book · seed 97',opus_forms_97:'Opus + forms · seed 97',
 astra_97:'Astra book · seed 97',astra_forms_97:'Astra + forms · seed 97',
 poet_last050_space:'Poet · final, 0.5 + space',poet_last060_space:'Poet · final, 0.6 + space',poet_raw:'Poet · raw'
};
const presets=[
 ['Original judging','river','poet','These are the original draws, displayed by model. The judge saw anonymous, shuffled sides.'],
 ['Fresh draws','river','poet','Same two checkpoints and settings, new seeds. The first ten openings match the historical comparison.'],
 ['Original books only','river_book','poet','River’s book-only run has different training settings from its mixed run. Poet is unchanged.'],
 ['Two modes of River','river','river_free','Same mixed River weights, different style signal.'],
 ['Poet’s two checkpoints','poet','poet_final','Step 1,000 minimized validation loss. Step 2,000 was the last saved state.'],
 ['What if Poet sampled cooler?','poet','poet_050','The same selected checkpoint at 0.7 and 0.5, with top-20 sampling.'],
 ['Opus book with or without forms','opus_41','opus_forms_41','New controlled runs using Poet’s architecture and the same initialization. Only the data treatment changes.'],
 ['Astra book with or without forms','astra_41','astra_forms_41','These also use Poet’s character network. The right-hand training pool adds River’s variations.'],
 ['New test · Poet settings','poet','poet_last050_space','Twenty separate openings. Compare the original with step 2,000, temperature 0.5 and a space after the prompt.'],
 ['New test · River vs adjusted Poet','river','poet_last050_space','The same fresh prompts and seeds, with the original River and the adjusted Poet.'],
 ['New test · the two books','river_book','poet_last050_space','River’s book-only run and the adjusted Poet. No short forms were used in either training set.'],
 ['New test · original settings','river','poet','The original configurations on 20 three-word phrases absent from both training sets.'],
 ['Custom comparison','river','poet','All new runs use the same eight seeds. The title-only option supplies a title instead of an opening line.']
];
function setOptions(el,keys,names){
 el.replaceChildren();
 for(const key of keys) el.add(new Option(names[key],key));
}
function add(parent,type,text,cls){
 const node=document.createElement(type);
 if(text!=null) node.textContent=text;
 if(cls) node.className=cls;
 parent.append(node);return node;
}
const custom=presets.length-1;
const isCheck=n=>presets[n][0].startsWith('New test');
let draw=0;
function selectPreset(keep=false){
 const choice=+$('preset').value;
 const pub=choice===0;
 let i=+$('opening').value;
 const prompts=isCheck(choice)?data.checkPrompts:data.prompts;
 const promptKeys=prompts.map((_,n)=>n).slice(0,pub?10:20);
 setOptions($('opening'),promptKeys,prompts);
 $('opening').value=i<promptKeys.length?i:0;
 for(const [side,index] of [['left',1],['right',2]]){
  $(side).disabled=pub||isCheck(choice);
  if(!keep) $(side).value=presets[choice][index];
 }
 if(pub)draw=0;
 render();
}
function render(){
 const i=+$('opening').value, choice=+$('preset').value, pub=choice===0;
 $('counter').textContent=pub?'Original':(draw+1)+' of 8';
 $('prev').disabled=$('next').disabled=pub;
 $('hint').textContent=presets[choice][3]+
   ([$('left').value,$('right').value].includes('poet_title')?' All title-only lines are eligible for matching.':' Bold text marks the opening. Matching starts on the next line.');
 for(const side of ['left','right']){
  const name=$(side).value;
  const r=data.samples[name+(pub?'_published':isCheck(choice)?'_confirm':'')][pub?i:i*8+draw];
  $(side+'Text').replaceChildren();
  const lines=r.text.split('\n');
  const prompt=(isCheck(choice)?data.checkPrompts:data.prompts)[i];
  for(let n=0;n<lines.length;n++){
   if(n)$(side+'Text').append('\n');
   const str=lines[n];
   if(r.hits[n]){
    const el=add($(side+'Text'),'mark',str);
    el.title=r.hits[n].toLocaleString('en-US')+' occurrences in training';
   }else if(!n&&name!=='poet_title'&&str.startsWith(prompt)){
    add($(side+'Text'),'b',prompt);
    $(side+'Text').append(str.slice(prompt.length));
   }else $(side+'Text').append(str);
  }
  if(!r.text.trim())$(side+'Text').append('No continuation.');
  const grade=pub?'Judge '+r.grade+'/7 · ':'';
  $(side+'Stats').textContent=grade+r.matches+' of '+r.lines+' lines matched training';
  $('seed').textContent='Generation seed '+r.seed;
 }
}
setOptions($('preset'),presets.map((_,i)=>i),presets.map(p=>p[0]));
for(const id of ['left','right']){
 setOptions($(id),Object.keys(labels),labels);
 $(id).onchange=()=>{$('preset').value=custom;selectPreset(true)};
}
$('preset').onchange=()=>selectPreset();
$('opening').onchange=render;
$('prev').onclick=()=>{draw=(draw+7)%8;render()};
$('next').onclick=()=>{draw=(draw+1)%8;render()};
$('highlight').onchange=()=>$('spread').classList.toggle('hideMatches',!$('highlight').checked);
$('openCheck').onclick=()=>{$('preset').value=presets.findIndex((_,n)=>isCheck(n));draw=0;selectPreset()};
selectPreset();
function bar(where,label,v,max,color,caption){
 const row=add($(where),'div',null,'bar');
 add(row,'span',label);
 const fill=add(add(row,'div',null,'track'),'i');
 fill.style.width=100*v/max+'%';fill.style.background=color;
 add(row,'b',caption);
}
function row(id,entries){
 const tr=add($(id),'tr');
 for(const item of entries)add(tr,'td',item);
}
const sea='var(--sea)',brick='var(--brick)';
for(const [id,title,c] of [['river','River · short',sea],['river_free','River · free',sea],['river_book','River · book',sea],['poet','Poet',brick]]){
 bar('overlap',title,s[id].line_pct,100,c,s[id].line_pct.toFixed(1)+'%');
}
for(const [book,label] of [['opus','Opus'],['astra','Astra']]){
 for(const forms of [false,true]){
  const keys=[41,97].map(n=>book+(forms?'_forms':'')+'_'+n);
  const average=f=>keys.map(f).reduce((a,b)=>a+b)/2;
  const loss=average(k=>s[k].smol);
  bar('effect',label+(forms?' + forms':' book'),loss,8,forms?sea:brick,loss.toFixed(2));
  row('valTable',[label,forms?'18,928':'None',average(k=>data.validation[k][book].nats).toFixed(3),
    average(k=>data.validation[k].forms.nats).toFixed(3)]);
 }
}
for(const [n,v] of Object.entries(data.context.nats)){
 if([1,4,8,32,128].includes(+n))bar('context',n+(+n===1?' character':' characters'),v,3,brick,v.toFixed(3));
}
for(const [k,n] of Object.entries(labels)){
 const r=s[k], metrics=[r.smol.toFixed(3),r.pythia.toFixed(3),r.counts.matches+' / '+r.counts.lines];
 if(['river','river_book','poet','poet_final','poet_050','river_free'].includes(k))
   row('mainTable',[n,...metrics]);
 row('allTable',[n,r.n,r.n-r.empty,...metrics]);
}
for(const name of ['poet','poet_last050_space','river_book','river']){
 const r=data.extra.conditions[name];
 row('checkTable',[labels[name],r.smol.toFixed(3),r.pythia.toFixed(3),r.repeated_trigram+' / '+r.n,
    r.counts.opening_changed+' / '+r.n]);
}
for(const [id,label] of [['poet_minus_river','Poet vs River'],['poet_minus_river_book','Poet vs River book only'],['no_match','No exact line match'],['all_controls','Strict subset'],['crossover','Poet network without vs with forms']]){
 const diffs=['smol','pythia'].map(key=>id==='crossover'?data.summary[key].crossover.both:data.summary[key].pairs[id]);
 const fmt=x=>x.toFixed(2);
 row('diffTable',[label+' ('+diffs[0].pairs+' pairs)',...diffs.map(d=>fmt(d.mean)+' ['+fmt(d.lo)+', '+fmt(d.hi)+']')]);
}
