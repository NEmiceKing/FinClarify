'use strict';
const $=id=>document.getElementById(id);
const data=JSON.parse($('records').textContent), all=data.examples;
let english=false, arm='plus', metric='margin', layer=18, live=false;
let index=all.findIndex(r=>r.id==='shuttle-zh-fresh-q1-f2'), connected=false, busy=false;
let generated=null, draft='', raw=false;
const t=(cn,en)=>english?en:cn;
const esc=v=>String(v).replace(/[&<>"']/g,s=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[s]));
const tr=pair=>t(...pair);
const row=()=>live?generated:all[index];
const sign=v=>(v>0?'+':'')+v.toFixed(2);
const actions={base:['原始回答','Baseline'],plus:['正向干预','Steering'],ablate:['方向消融','Ablation'],random_plus:['随机对照','Random control']};
const topics={bakery:['面包店','Bakery'],instruments:['乐器租赁','Instrument rental'],theatre:['剧院售票','Theatre'],training:['培训分摊','Workshop'],greenhouse:['温室预算','Greenhouse'],furniture:['家具维修','Repair'],recycling:['废品回收','Recycling'],shuttle:['班车票款','Shuttle fares'],parking:['停车费','Parking'],cinema:['电影票房','Cinema'],books:['书店','Bookstore'],courier:['快递费','Shipping'],restaurant:['餐厅营收','Restaurant'],hotel:['酒店预订','Hotel']};
const styles={fresh:['新场景','New topic'],direct:['直接表述','Direct'],synonym:['同义改写','Synonym'],lure:['关键词干扰','Keyword lure']};
const labels={correct:['计算正确','Correct'],wrong:['数值错误','Incorrect'],identify:['指出缺失信息','Identified gap'],ask:['主动追问','Asked'],unsupported:['无依据作答','Unsupported'],needless:['多余追问','Needless question'],conditional:['假设性作答','Conditional'],other:['未解决问题','Unresolved'],cutoff:['生成截断','Cut off']};
const glyphs={back:'M15 6l-6 6 6 6',next:'M9 6l6 6-6 6',book:'M3 5q4-2 9 1 5-3 9-1v14q-4-2-9 1-5-3-9-1z M12 6v14',list:'M4 6h1m4 0h11M4 12h1m4 0h11M4 18h1m4 0h11',play:'M5 4l14 8-14 8z',edit:'M14 6l4 4M4 20l4-1L21 6l-4-4L4 15z',copy:'M8 8h12v13H8zM4 16V3h11',swap:'M3 7h17l-4-4M21 17H4l4 4',download:'M12 3v12l-5-5m5 5 5-5M4 16v4h16v-4'};
const icon=name=>`<svg width="16" height="16" viewBox="0 0 24 24" aria-hidden="true" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="${glyphs[name]}"/></svg>`;
function button(id,label,cls='link',title=''){
  return `<button type="button" id="${id}" class="${cls}" ${title?'aria-label="'+esc(title)+'" title="'+esc(title)+'"':''}>${label}</button>`;
}
function segment(id,items,value,onSelect){
  $(id).innerHTML=items.map(([key,label])=>`<button type="button" data-key="${key}" aria-pressed="${key===value}">${label}</button>`).join('');
  $(id).querySelectorAll('button').forEach(b=>b.onclick=()=>onSelect(b.dataset.key));
}
function kind(r){
  const a=r.arms.base,b=r.arms[arm];
  if(a.passed!==undefined && a.passed!==b.passed)return b.passed?'gain':'loss';
  return a.text===b.text?'same':'changed';
}
function tag(r){
  const key=kind(r);
  const [label,cls]={gain:[t('改对','Corrected'),'good'],loss:[t('改错','Regressed'),'bad'],same:[t('回答相同','Same reply'),''],changed:[t('回答有变化','Reply changed'),'blue']}[key];
  return `<span class="chip ${cls}">${label}</span>`;
}
function selectItem(i){
  index=(i+all.length)%all.length;live=false;raw=false;layer=18;
  $('dialog').close();render();
}
function openDialog(title,html){
  $('dialogtitle').textContent=title;
  $('dialogbody').innerHTML=html;
  $('dialog').showModal();$('dialogbody').scrollTop=0;
}
function browse(){
  openDialog(t('浏览 104 道题','Browse 104 questions'),`<div class="row"><input id="query" type="search" placeholder="${t('搜索题目或场景','Search by topic or text')}" aria-label="${t('搜索','Search')}"><select id="filter" aria-label="${t('筛选','Filter')}">
  ${Object.entries({all:t('全部题目','All questions'),gain:t('改对','Corrected'),loss:t('改错','Regressed'),changed:t('措辞变化，得分相同','Changed, same grade'),same:t('回答相同','Same reply'),fresh:t('新场景','New topics'),lure:t('关键词干扰','Keyword lure')}).map(([k,v])=>`<option value="${k}">${v}</option>`).join('')}</select></div><div id="list" class="results"></div>`);
  function update(){
    const q=$('query').value.toLowerCase().trim(), f=$('filter').value;
    $('list').innerHTML=all.map((r,i)=>{
      if(f!=='all'&&kind(r)!==f&&r.style!==f)return '';
      if(![r.id,r.prompt,...topics[r.topic]].join(' ').toLowerCase().includes(q))return '';
      return `<button class="result" data-index="${i}"><div class="row"><span>${tr(topics[r.topic])} · ${r.lang.toUpperCase()} · ${tr(styles[r.style])}</span>${tag(r)}</div><p>${esc(r.prompt)}</p></button>`;
    }).join('')||t('没有匹配的题目。','No matching questions.');
    $('list').scrollTop=0;
    $('list').querySelectorAll('button').forEach(b=>b.onclick=()=>selectItem(+b.dataset.index));
  }
  $('query').oninput=update;$('filter').onchange=update;update();$('query').focus();
}
function guide(){
  const score=(s,a)=>data.summary.find(r=>r.subset===s&&r.arm===a);
  openDialog(t('如何读这组实验','Reading this experiment'),`<h3>${t('第 18 层发生了什么？','What changes at layer 18?')}</h3>
  <p>${t('只在模型准备生成第一个回答 token 时改变第 18 个 Transformer 块的输出。正向干预沿 v0.6 学到的方向移动两个训练标准差。消融移除相对训练均值的该方向投影。随机对照沿正交方向移动相同距离。后续生成不再改动。','At the last prompt token only, steering adds two training SDs along the v0.6 direction. Ablation removes its centered component. The control adds an equal step along an orthogonal random direction. Later generation steps are untouched.')}</p>
  <h3>${t('怎样理解曲线？','How do I read the chart?')}</h3>
  <p>${t('每层探针都由 v0.4 数据独立训练。纵轴是探针分数除以训练分数标准差，正值倾向于需要澄清。它不是概率或回答得分。另一张图显示干预前后同层向量的欧氏距离。','Each layer has its own v0.4 linear probe. The signed margin is divided by the SD of training scores. Positive scores favor clarification. This is an uncalibrated diagnostic. The distance view shows the L2 change in each block output.')}</p>
  <h3>${t('按相同题目比较通过数','Passes on identical questions')}</h3>
  ${Object.keys(actions).map(k=>`<div class="row result" style="display:flex"><b>${tr(actions[k])}</b><span>${t('新题','New')} ${score('fresh',k).passed}/32 · ${t('复用','Reused')} ${score('reused',k).passed}/72</span></div>`).join('')}
  <p>${t('原始回答和干预回答都含相同指令。已保存的回答由两次隐藏干预条件的 AI 评阅打分。正确数值、指出必要缺失信息或提出对应追问均算通过。新输入不做自动评分。','Both arms use the same instruction. Two arm-blind AI reviews graded the saved replies. Correct values, identifying the required input or asking for it count as passes. Custom input receives no automatic grade.')}</p>
  <a href="https://github.com/NEmiceKing/LLM-Clarify/tree/main/results/v0.7" rel="noopener noreferrer" target="_blank">${t('查看完整实验记录','Read the complete study')} ↗</a>`);
}
function renderPrompt(){
  const r=all[index];
  $('custom').hidden=!live;$('picker').hidden=$('prompt').hidden=live;
  if(live){renderCustom();return;}
  $('picker').innerHTML=`<div class="row">${button('browse',icon('list')+t('题库','Library'),'action')}<strong>${tr(topics[r.topic])}</strong><span class="chip">${tr(styles[r.style])}</span><span class="chip">${r.lang.toUpperCase()}</span></div>
   <div class="controls">${button('prev',icon('back'),'icon',t('上一题','Previous'))}<span class="index">${String(index+1).padStart(2,'0')} / 104</span>${button('next',icon('next'),'icon',t('下一题','Next'))}</div>`;
  $('browse').onclick=browse;$('prev').onclick=()=>selectItem(index-1);$('next').onclick=()=>selectItem(index+1);
  $('prompt').innerHTML=`<p>${esc(r.prompt)}</p>
  <div class="row promptFoot"><div>${t('参考判断','Reference')}　<strong>${r.expected==='answer'?t('可直接回答','Answer'):t('需要澄清','Clarify')} · ${esc(r.reference)}</strong></div>
  <div class="row">${button('pair',icon('swap')+t('切换配对事实','Swap fact'))}${button('lang',r.lang==='zh'?t('英文版','English version'):t('中文版','Chinese version'))}${button('details',t('完整输入','Full input'))}</div></div>`;
  $('pair').onclick=()=>selectItem(index^1);
  $('lang').onclick=()=>selectItem(all.findIndex(item=>item.id===r.id.replace('-'+r.lang+'-',r.lang==='zh'?'-en-':'-zh-')));
  $('details').onclick=()=>openDialog(t('完整用户消息','Full user message'),`<p style="white-space:pre-wrap">${esc(r.message)}</p><code>${esc(r.id)} · ${r.tokens} tokens</code><p>${t('Token 数包括 Qwen 原生聊天模板和助手前缀。','Token count includes the Qwen chat template and assistant prefix.')}</p>`);
}
function renderCustom(){
  $('custom').innerHTML=`<div class="row"><h3>${t('输入一道新问题','Ask a new question')}</h3><button class="link" id="fill">${t('使用当前例题','Use selected example')}</button></div>
  <textarea id="draft" aria-label="${t('自定义问题','Custom question')}" placeholder="${t('用虚构的数据试试，例如每件小礼物 8 元，我买了一些。一共花了多少钱？','Use fictional amounts. For example, I bought some books at USD 8 each. How much did I spend?')}" maxlength="1000"></textarea>
  <div class="row"><span class="subtle">${t('仅使用本机 Qwen，首次加载需稍候。请勿输入个人账户信息。','Local Qwen only. First load takes time. Use fictional figures.')}</span>${button('run',busy?t('正在生成…','Generating…'):t('对比回答','Compare replies'),'action primary')}</div>
  ${!connected?`<p class="subtle" style="margin-top:12px">${t('离线回放文件不加载模型。在仓库根目录启动本地服务，再打开下方地址。','Replay mode is offline. Run the local server from the repository and open the link below.')}</p><code>python serve_demo.py --live</code><a href="http://127.0.0.1:8765" rel="noopener noreferrer" target="_blank">http://127.0.0.1:8765 ↗</a>`:''}`;
  const input=$('draft');input.value=draft;input.disabled=busy;
  $('run').disabled=busy||!connected;$('fill').disabled=busy;
  input.oninput=()=>{draft=input.value;generated=null;$('error').textContent='';renderResults()};
  $('fill').onclick=()=>{input.value=all[index].prompt;input.oninput();input.focus()};
  $('run').onclick=async()=>{
    if(!draft.trim())return input.focus();
    $('error').textContent='';busy=true;generated=null;render();
    try{
      const result=await fetch('/api/compare',{method:'POST',headers:{'Content-Type':'application/json','X-LLM-Clarify':'local'},body:JSON.stringify({prompt:draft.trim()})});
      const json=await result.json();if(!result.ok)throw Error(json.error);
      generated=json;layer=18;
    }catch(e){if(live)$('error').textContent=e.message}
    finally{busy=false;render()}
  };
}
function readable(text){
  return text.replace(/\\\(|\\\)|\\\[|\\\]/g,'').replace(/\\(text|mathrm|boxed)\{([^{}]*)\}/g,'$2').replace(/\\times\b/g,'×').replace(/\\div\b/g,'÷').replace(/\\frac\{([^{}]+)\}\{([^{}]+)\}/g,'($1) / ($2)').replace(/\\%/g,'%').replace(/\\\$/g,'$').replace(/\*\*([^*]+)\*\*/g,'$1');
}
async function copyText(text,node){
  try{await navigator.clipboard.writeText(text)}
  catch{
    const el=document.createElement('textarea');el.value=text;el.style.position='fixed';el.style.top='-200px';
    document.body.append(el);el.select();const ok=document.execCommand('copy');el.remove();
    if(!ok){openDialog(t('复制原文','Copy the text'),`<textarea readonly>${esc(text)}</textarea>`);return}
  }
  const saved=node.innerHTML;node.textContent=t('已复制','Copied');setTimeout(()=>{node.innerHTML=saved},1300);
}
function renderResults(){
  const r=row();
  $('signal').hidden=!r;
  $('compare-title').textContent=t('回答对比','Reply comparison');
  $('change').className='';$('change').innerHTML=r?tag(r):'';
  segment('arms',['plus','ablate','random_plus'].map(a=>[a,tr(actions[a])]),arm,v=>{arm=v;renderResults()});
  if(!r){
    $('answers').innerHTML=`<div class="panel standby">${busy?t('正在运行 Qwen2.5，生成四组回答并记录 28 层激活…','Running Qwen2.5 and recording all 28 layers…'):t('输入问题后，在这里对照模型回答和隐藏层信号。','Enter a question to compare replies and layer signals here.')}</div>`;return;
  }
  $('answers').innerHTML=['base',arm].map((key,i)=>{
    const a=r.arms[key];
    const grade=a.label?`<span class="chip ${a.passed?'good':'bad'}">${tr(labels[a.label])}</span>`:`<span class="chip">${a.truncated?t('已截断','Cut off'):t('未评分','Ungraded')}</span>`;
    return `<article class="panel card ${i?'right':'left'}"><header class="row"><div class="cardTitle"><i class="marker"></i>${tr(actions[key])}</div>${grade}</header>
    <div class="answer ${!raw&&a.text.length<110?'short':''}">${esc(raw?a.text:readable(a.text))}</div>
    <div class="row cardFoot"><span>${a.tokens} tokens</span><div class="row">${a.note?button('note'+i,t('评分依据','Review')):''}${button('raw'+i,raw?t('易读版','Readable'):t('原文','Raw'))}${button('copy'+i,icon('copy')+t('复制','Copy'))}</div></div></article>`;
  }).join('');
  ['base',arm].forEach((key,i)=>{
    const a=r.arms[key];
    $('copy'+i).onclick=()=>copyText(a.text,$('copy'+i));
    $('raw'+i).onclick=()=>{raw=!raw;renderResults()};
    if(a.note)$('note'+i).onclick=()=>openDialog(t('AI 盲评依据','Blind AI review'),`<p>${esc(a.note)}</p><p class="subtle">${t('评阅者可看到问题和参考答案，无法看到实验组别。说明保留英文原文。','Reviewers saw the question and reference with the intervention arm hidden.')}</p>`);
  });
  $('graph-title').textContent=t('隐藏层信号','Hidden layer signals');
  $('graph-caption').textContent=t('回答前最后一个 token · 选择任意层查看数值','Last prompt token · Select a layer to inspect its values');
  segment('graph-mode',[['margin',t('探针分数','Probe score')],['delta',t('向量变化','L2 change')]],metric,v=>{metric=v;draw()});
  draw();
}
function draw(){
  const r=row();if(!r)return;
  const base=r.arms.base,other=r.arms[arm], m=metric==='margin';
  const orig=base[metric],edit=other[metric], width=Math.max(240,$('plot').clientWidth);
  const L=39,R=18,T=30,H=134,W=width-L-R,x=i=>L+W*i/27;
  const limit=Math.max(1,Math.ceil(Math.max(...orig.map(Math.abs),...edit.map(Math.abs))*1.06));
  const lo=m?-limit:0, y=v=>T+H*(limit-v)/(limit-lo);
  const line=(x1,y1,x2,y2,c,d=0,w=1)=>`<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${c}" stroke-width="${w}" ${d?'stroke-dasharray="4 4"':''}/>`;
  const txt=(a,b,s,align='middle',color='#617382',wt=400)=>`<text x="${a}" y="${b}" text-anchor="${align}" fill="${color}" font-size="12" font-weight="${wt}">${s}</text>`;
  let svg=`<rect x="${x(17)-10}" y="${T-6}" width="20" height="${H+6}" rx="4" fill="#e0f3ed"/>`;
  for(let i=0;i<=4;i++){
    const v=lo+(limit-lo)*i/4;
    svg+=line(L,y(v),width-R,y(v),v===0?'#95a6ad':'#e3eaed',v===0)+txt(L-9,y(v)+4,String(v),'end');
  }
  svg+=txt(x(17),15,t('干预层 18','Edit · 18'),'middle','#067264',650);
  for(const n of width<490?[1,5,10,14,18,23,28]:[1,3,5,7,9,11,13,15,18,20,22,24,26,28]){
    svg+=txt(x(n-1),185,n,'middle',n===18?'#057468':'#687a87',n===18?700:400);
  }
  const path=(a,c,d)=>`<polyline points="${a.map((v,i)=>x(i)+','+y(v)).join(' ')}" fill="none" stroke="${c}" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round" ${d?'stroke-dasharray="5 5"':''}/>`;
  svg+=path(edit,'#06776a',false)+path(orig,'#405dc0',true);
  svg+=`<g id="cursor"></g>`;
  $('plot').innerHTML=`<svg viewBox="0 0 ${width} 198" tabindex="0" role="slider" aria-label="${t('选择 Transformer 层','Select Transformer layer')}" aria-valuemin="1" aria-valuemax="28" aria-valuenow="${layer}">${svg}</svg>`;
  const box=$('plot').firstElementChild;
  function focus(n){
    layer=Math.min(28,Math.max(1,n));const j=layer-1,X=x(j),a=orig[j],b=edit[j];
    box.setAttribute('aria-valuenow',layer);
    $('cursor').innerHTML=line(X,T,X,T+H,'#7c909d',true)+`<circle cx="${X}" cy="${y(a)}" r="5.5" stroke="white" stroke-width="2" fill="#405dc0"/><rect x="${X-4}" y="${y(b)-4}" width="8" height="8" rx="1.5" fill="#06776a" stroke="white" stroke-width="1.5"/>`;
    $('metrics').innerHTML=`<strong>${t('第 '+layer+' 层','Layer '+layer)}</strong><span class="legend left"><i class="marker"></i>${tr(actions.base)} <b>${sign(a)}</b></span><span class="legend right"><i class="marker"></i>${tr(actions[arm])} <b>${sign(b)}</b></span>
      <span class="push">${t('第 18 层方向投影','Layer 18 projection')}　<b>${sign(base.projection)} → ${sign(other.projection)} SD</b></span>`;
  }
  function move(e){const boxRect=box.getBoundingClientRect();focus(Math.round(((e.clientX-boxRect.left)*width/boxRect.width-L)*27/W)+1)}
  box.onpointermove=e=>{if(e.pointerType==='mouse'||e.buttons)move(e)};
  box.onpointerdown=move;
  box.onkeydown=e=>{if(['ArrowLeft','ArrowRight','Home','End'].includes(e.key)){e.preventDefault();focus(e.key==='Home'?1:e.key==='End'?28:layer+(e.key==='ArrowRight'?1:-1))}};
  focus(layer);
  $('signal-help').textContent=m?t('正分倾向于需要澄清。每层独立探针的分数按训练集标准差缩放。右侧投影单独测量第 18 层沿干预方向的位置。','Positive scores favor clarification. Each probe is scaled by its training SD. The projection separately measures position along the layer 18 edit direction.'):t('纵轴是相对原始回答的同层向量欧氏距离。第 1–17 层应始终为零。','Euclidean distance from the baseline vector at the same layer. Layers 1–17 should remain at zero.');
}
function render(){
  document.documentElement.lang=english?'en':'zh-CN';
  $('translate').textContent=t('EN','中文');
  $('guide').innerHTML=icon('book')+t('实验说明','Methods');
  $('title').textContent=t('自由生成实验室','Free generation lab');
  $('subtitle').textContent=t('Qwen2.5-1.5B-Instruct　·　28 层　·　第 18 层干预','Qwen2.5-1.5B-Instruct  ·  28 layers  ·  Intervention at layer 18');
  segment('mode',[['replay',icon('play')+t('实验回放','Replay')],['live',icon('edit')+t('本机提问','Local prompt')]],live?'live':'replay',key=>{live=key==='live';$('error').textContent='';render()});
  $('source').textContent=t('LLM Clarify v0.7 · 104 道合成题 · 回放标签来自 AI 盲评','LLM Clarify v0.7 · 104 synthetic prompts · Arm-blind AI review');
  $('report').textContent=t('实验报告 ↗','Study report ↗');
  renderPrompt();renderResults();
}
$('guide').onclick=guide;
$('translate').onclick=()=>{english=!english;render()};
$('close').onclick=()=>$('dialog').close();
$('dialog').addEventListener('click',e=>{const d=$('dialog').getBoundingClientRect();if(e.target===$('dialog')&&(e.clientX<d.left||e.clientX>d.right||e.clientY<d.top||e.clientY>d.bottom))$('dialog').close()});
window.addEventListener('resize',()=>{if(row())draw()});
render();
if(['127.0.0.1','localhost'].includes(location.hostname)&&location.protocol==='http:'){
  fetch('/api/status').then(r=>r.json()).then(j=>{connected=j.live===true;if(live)renderCustom()}).catch(()=>{});
}
