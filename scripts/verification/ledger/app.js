'use strict';
const $ = id => document.getElementById(id);
function el(tag, text='', cls='') {
  const node=document.createElement(tag);
  node.textContent=text;
  node.className=cls;
  return node;
}
const repository='https://github.com/xiaolv-667/advanced_compiler_agent/';
const verdict={direct:'直接达标',exempt:'申请豁免',failed:'未达标'};
const first={6:'核对临界用例',11:'比对计时方法',15:'排查内核拒绝',61:'核对代表值'};
const number=n=>n==null?'—':String(+n.toFixed(6));
const pct=n=>n==null?'—':number(n)+'%';
const category={sparse_cv:'稀疏 CV',cv:'CV',other:'其余'};
let metric='mfu';
const label=()=>metric==='mfu'?'MFU':'MBU 试算';
function gap(value,target){
  if(value==null)return el('span','缺值','delta secondary');
  if(value===target)return el('span','压线未过','delta caution');
  const d=Math.abs(value-target);
  const out=el('span',(value>target?'超 ':'差 ')+(d<0.0001?'<0.0001':+d.toFixed(4)),
    'delta '+(value>target?'above':'caution'));
  out.title=value+'% 对照 > '+target+'%，单位为百分点';
  return out;
}
function tally(x,key=metric){
  const cases=data.byOp[x.op].cases;
  const pass=cases.filter(c=>c[key]>x.target).length;
  const missing=cases.filter(c=>c[key]==null).length;
  return [pass,cases.length-pass-missing,missing];
}
function counts(values){
  const line=el('div','','counts');
  line.append(el('span','过线 '+values[0],'above'),el('span','未过 '+values[1],'caution'),el('span','缺值 '+values[2],'secondary'));
  return line;
}
const pageSize=12;
let data, visible, current, page=1, scope='all', token='';
const records=op=>data.history.filter(x=>x.op===op);
const measured=cases=>cases.filter(c=>c.us!=null).length;
const match=(word,text)=>text.toLowerCase().includes(word.trim().toLowerCase());

async function request(path,body) {
  const res=await fetch('./api/'+path,{
    method:body?'POST':'GET',
    headers:{Authorization:'Bearer '+token,'Content-Type':'application/json'},
    body:JSON.stringify(body),credentials:'omit',redirect:'error'
  });
  if(res.status===401)token='';
  if(!res.headers.get('content-type')?.includes('application/json'))throw Error('无法读取台账，请检查连接');
  const result=await res.json();
  if(!res.ok)throw Error(result);
  return result;
}
$('signin').onsubmit=async e=>{
  e.preventDefault();
  token=$('access').value.trim();
  $('access').value='';
  try { start(await request('snapshot')); }
  catch(err){ $('auth-error').textContent=err.message; }
};
$('logout').onclick=()=>location.reload();
$('refresh').onclick=async()=>{
  $('refresh').disabled=true;
  try{
    const next=await request('snapshot');
    data.history=next.history||[];
    data.verification=next.verification;
    data.reference=next.reference;
    data.diagnostics=next.diagnostics;
    data.aliases=next.aliases;
    updateQueue();
    filter();
    $('refresh').textContent='同步记录';
  }catch(err){$('refresh').textContent='同步失败，点击重试'}
  finally{$('refresh').disabled=false}
};
$('guide').onclick=()=>$('readme').showModal();
document.querySelectorAll('.close').forEach(btn=>btn.onclick=()=>btn.closest('dialog').close());

function start(snapshot){
  data=snapshot;
  data.history??=[];
  $('signin').hidden=true;
  $('dashboard').hidden=false;
  $('mode').textContent={offline:'离线只读',reader:'在线只读',editor:'可追加记录'}[data.role];
  $('logout').hidden=data.role==='offline';
  $('refresh').hidden=data.role==='offline';
  $('entry').hidden=data.role!=='editor';
  $('source').textContent='快照 '+data.commit.slice(0,8)+' ↗';
  $('source').href=repository+'tree/'+data.commit;
  $('standard').href=repository+'blob/'+data.commit+'/02-验收口径/性能标准.md';
  const owners=[...new Set(data.ops.map(x=>x.owner))].sort();
  for(const o of owners)$('owner').add(new Option(o,o));
  const cases=Object.values(data.byOp).flatMap(g=>g.cases);
  const pending=data.ops.filter(x=>x.pending);
  const missing=pending.flatMap(x=>data.byOp[x.op].cases).length;
  const known=measured(cases);
  const stats=[
    ['算子总数',data.ops.length,owners.length+' 位负责人 · 共 '+cases.length+' 条用例'],
    ['已有历史耗时',known,'按算子和用例名去重'],
    ['待补逐例明细',missing,pending.length+' 个算子 · 由规格展开'],
    ['其余无耗时',cases.length-known-missing,'内核拒绝、回退或未验证']
  ];
  for(const [name,count,desc] of stats){
    const box=el('section',name);
    box.append(el('strong',count),el('small',desc));
    $('score').append(box);
  }
  $('op-count').textContent=data.ops.length;
  $('views').hidden=data.role==='offline'&&!data.verification;
  updateQueue();
  filter();
}

const states={queued:'排队中',running:'复验中',verified:'复验完成',failed:'复验失败',blocked:'已阻塞',superseded:'已被替代'};
const knowledge={published:'事实已入库',pending_validation:'待验证',rejected:'未准入'};
const cpu={passed:'通过',failed:'失败',not_run:'未执行'};
const when=value=>value?new Date(value).toLocaleString('zh-CN',{hour12:false}):'—';
const timing=value=>Number.isFinite(value)&&value>0?number(value):'—';
const comparable=j=>j.status==='verified'&&j.baseline_us>0&&j.candidate_us>0;
function badge(value,labels){
  const text=labels[value]||'未记录';
  return el('span',text,'tag '+(labels[value]?value:''));
}
function change(job){
  const {baseline_us:b,candidate_us:c}=job;
  if(!comparable(job))return el('span','—','secondary');
  if(c===b)return el('span','持平','secondary');
  const delta=Math.abs((c-b)/b)*100;
  return el('strong',(c<b?'↓ ':'↑ ')+(delta<0.01?'<0.01':+delta.toFixed(2))+'%',c<b?'above':'caution');
}
let jobs=[],latestJobs=[],jobPage=1;
const latestByCase=new Map();
const caseKey=(op,name)=>JSON.stringify([op,name]);
const latestJob=(op,name)=>latestByCase.get(caseKey(op,name));
const dualStatus=(j,diagnostic)=>!j?(diagnostic?'暂无选型记录':'未测'):j.status==='verified'?'通过':'失败';
const referenceLabels={matched:'一致',unchecked:'未核对',error:'出错',mismatch:'不一致',
  skipped:'已跳过',timeout:'超时',interrupted:'已中断'};
const referenceStatus=(op,name)=>referenceLabels[data.reference?.[op]?.[name]]||'';
const diagnosticLabels={matched:'一致',error:'出错',mismatch:'不一致',incomplete:'未完成'};
function diagnosticText(result){
  if(!result)return '';
  const {kind,status,matched,total}=result;
  const count=matched+'/'+total;
  return kind+' · '+diagnosticLabels[status]+(status==='matched'?' '+count:'（匹配 '+count+'）');
}
const historyNote=(c,diagnostic)=>c.reason||(c.us==null?(diagnostic?'950 历史耗时缺失':'回退或未验证'):'');
function dualCounts(op,cases){
  const originals=cases.filter(c=>!data.aliases?.[op]?.[c.name]);
  const tested=originals.map(c=>latestJob(op,c.name)).filter(Boolean);
  const passed=tested.filter(j=>j.status==='verified').length;
  const diagnostics=originals.map(c=>data.diagnostics?.[op]?.[c.name]).filter(Boolean);
  return ['910 双种子选型通过 '+passed+'/'+originals.length,
    tested.length>passed&&'失败 '+(tested.length-passed),
    tested.length<originals.length&&(diagnostics.length?'暂无选型记录 ':'未测 ')+(originals.length-tested.length),
    diagnostics.length>0&&'独立诊断一致 '+diagnostics.filter(d=>d.status==='matched').length+'/'+diagnostics.length,
    originals.length<cases.length&&'另有重复记录 '+(cases.length-originals.length)].filter(Boolean).join(' · ');
}
const variantFilter=el('select');
for(const label of ['选型变化','两次均保留同一候选','两次均保留基线']){
  $('job-state').add(new Option(label,label));
}
variantFilter.id='job-variant';
variantFilter.setAttribute('aria-label','筛选参与过测试的变体，含未通过的变体');
variantFilter.hidden=true;
$('job-search').parentElement.before(variantFilter);
function jobVariants({study}){
  return study?[study.baseline,study.candidate,...Object.keys(study.rank_us),...Object.keys(study.rejected)].filter(Boolean):[];
}
function updateQueue(){
  jobs=[...(data.verification?.jobs||[])].sort((a,b)=>(Date.parse(b.updated)||0)-(Date.parse(a.updated)||0));
  latestByCase.clear();
  for(const j of jobs){
    if(j.protocol!=='rank75-check193-abba-v1'||!['verified','failed'].includes(j.status))continue;
    const key=caseKey(j.op,j.case);
    if(!latestByCase.has(key))latestByCase.set(key,j);
  }
  latestJobs=[...latestByCase.values()];
  $('study-latest').hidden=!latestJobs.length;
  if(!latestJobs.length)$('job-latest').checked=false;
  const passed=latestJobs.filter(j=>j.status==='verified');
  const kept=passed.filter(j=>j.study.decision==='保留候选');
  const tilelang=kept.filter(j=>j.study.kind==='TileLang').length;
  const hybrid=kept.filter(j=>j.study.kind==='TileLang 混合').length;
  $('study-counts').replaceChildren(
    el('span',latestJobs.length+' 个用例'),
    el('span','通过 '+passed.length,'above'),
    el('span','保留候选 '+kept.length+'（TileLang '+tilelang+' · 混合 '+hybrid+' · 框架 '+(kept.length-tilelang-hybrid)+'）'),
    el('span','保留基线 '+(passed.length-kept.length)),
    el('span','失败 '+(latestJobs.length-passed.length),'caution')
  );
  const audited=passed.filter(j=>j.study.audit?.postcheck);
  if(audited.length){
    const changes=audited.filter(j=>auditEvidence(j).outcome==='选型变化').length;
    $('study-counts').append(el('span','计时后复核通过 '+audited.length+' · 选型变化 '+changes));
  }
  const variants=[...new Set(jobs.flatMap(jobVariants))].sort();
  const previous=variantFilter.value;
  variantFilter.replaceChildren(new Option('全部变体',''),...variants.map(v=>new Option(v,v)));
  variantFilter.hidden=!variants.length;
  if(variants.includes(previous))variantFilter.value=previous;
  $('job-search').placeholder=variants.length?'算子、用例、变体、PR 或提交人':'算子、用例、PR 或提交人';
  $('job-count').textContent=jobs.length;
  $('synced').textContent=data.role==='offline'?'离线快照':'同步于 '+new Date().toLocaleTimeString('zh-CN',{hour12:false});
  const n=state=>jobs.filter(j=>j.status===state).length;
  const currentFailures=jobs.filter(j=>j.status==='failed'&&
    (j.protocol!=='rank75-check193-abba-v1'||latestJobs.includes(j))).length;
  const score=$('job-score');
  score.replaceChildren();
  score.hidden=!data.verification;
  const facts=data.verification?.facts;
  const measurements=facts?.filter(f=>f.kind==='measurement').length;
  const strategies=new Set(facts?.filter(f=>f.kind==='strategy').map(f=>
    JSON.stringify([...new Set(f.evidence)].sort())));
  const timed=jobs.filter(comparable);
  const faster=timed.filter(j=>j.candidate_us<j.baseline_us).length;
  const slower=timed.filter(j=>j.candidate_us>j.baseline_us).length;
  for(const [name,value,desc] of [
    ['待处理任务',n('queued')+n('running'),'排队 '+n('queued')+' · 复验中 '+n('running')],
    ['复验完成',n('verified'),'更快 '+faster+' · 更慢 '+slower+' · 持平 '+(timed.length-faster-slower)],
    ['需跟进',n('blocked')+currentFailures,'阻塞 '+n('blocked')+' · 当前失败 '+currentFailures+' · 历史失败 '+(n('failed')-currentFailures)],
    ['入库实测记录',measurements??'—','跨任务策略 '+(facts?strategies.size:'—')+' 条 · 按证据集去重']
  ]){
    const box=el('section',name);
    box.append(el('strong',value),el('small',desc));
    score.append(box);
  }
  renderJobs();
}
function switchView(queue){
  $('queue').hidden=!queue;
  $('inventory').hidden=$('export-tools').hidden=queue;
  $('queue-tab').setAttribute('aria-pressed',queue);
  $('inventory-tab').setAttribute('aria-pressed',!queue);
}
$('inventory-tab').onclick=()=>switchView(false);
$('queue-tab').onclick=()=>switchView(true);
$('job-search').oninput=$('job-state').onchange=$('job-latest').onchange=variantFilter.onchange=()=>{jobPage=1;renderJobs()};
$('job-prev').onclick=()=>{jobPage--;renderJobs()};
$('job-next').onclick=()=>{jobPage++;renderJobs()};

function renderJobs(){
  const q=$('job-search').value, state=$('job-state').value;
  const pool=$('job-latest').checked?latestJobs:jobs;
  const selected=pool.filter(j=>{
    const variants=jobVariants(j);
    return (!state||j.status===state||j.kb_status===state||auditEvidence(j).outcome===state)&&
      (!variantFilter.value||variants.includes(variantFilter.value))&&
      match(q,[j.op,j.case,j.author,j.head,j.id,j.fact_id,'#'+j.pr,j.study?.kind,...variants].join(' '));
  });
  const last=Math.max(1,Math.ceil(selected.length/pageSize));
  jobPage=Math.min(jobPage,last);
  const rows=$('jobs');
  rows.replaceChildren();
  for(const j of selected.slice((jobPage-1)*pageSize,jobPage*pageSize)){
    const op=data.ops.find(x=>x.op===j.op);
    const tr=el('tr'), name=el('td'), source=el('td'), status=el('td'), delta=el('td'), kb=el('td');
    const open=el('button',j.op||'未知算子','job-open');
    open.setAttribute('aria-label','查看复验证据 '+[j.op,j.case,j.id].join(' '));
    name.append(open,el('span',j.case||'用例未记录','owner'));
    if(j.study)name.append(el('span',j.study.kind+' · '+j.study.baseline+' → '+(j.study.candidate||'未选出'),'owner'));
    source.append(el('span',verdict[op?.sourceVerdict]||'未收录','tag'),
      el('span',[j.pr&&'#'+j.pr,j.author].filter(Boolean).join(' · '),'owner'));
    status.append(badge(j.status,states),el('span','CPU '+(cpu[j.cpu_check]||'未记录'),'owner'));
    if(j.study?.decision)status.append(el('span',j.study.decision,'owner'));
    const {outcome}=auditEvidence(j);
    if(outcome)status.append(el('span',outcome,outcome==='选型变化'?'owner caution':'owner'));
    const values=el('td',timing(j.baseline_us)+' → '+timing(j.candidate_us),'num');
    delta.append(change(j));
    kb.append(badge(j.kb_status,knowledge));
    tr.append(name,source,status,values,delta,kb,el('td',when(j.updated),'secondary'),el('td','›','arrow'));
    tr.onclick=()=>showJob(j,op);
    rows.append(tr);
  }
  $('job-empty').hidden=selected.length>0;
  $('job-empty').textContent=!data.verification?'当前快照没有复验数据。':
    jobs.length?'没有匹配的复验任务，请调整筛选条件。':'暂无复验任务。';
  $('job-counter').textContent=selected.length+' / '+pool.length+($('job-latest').checked?' 个用例':' 条任务');
  $('job-page').textContent=jobPage+' / '+last;
  $('job-prev').disabled=jobPage===1;
  $('job-next').disabled=jobPage===last;
}

function auditEvidence(job){
  if(job?.status!=='verified'||job.study?.audit?.postcheck!==true)return {};
  const {study,module,sha256,environment}=job;
  const device=environment.split(' ')[0];
  const prior=jobs.find(j=>j.status==='verified'&&j.protocol===job.protocol&&
    j.op===job.op&&j.case===job.case&&j.module===module&&j.sha256===sha256&&j.study.calls===study.calls&&
    j.environment.split(' ')[0]===device&&Date.parse(j.updated)<Date.parse(job.updated));
  if(!prior)return {audit:study.audit};
  const changed=prior.study.selected!==study.selected||prior.study.decision!==study.decision;
  const outcome=changed?'选型变化':study.decision==='保留基线'?'两次均保留基线':'两次均保留同一候选';
  return {audit:study.audit,prior,outcome};
}
function showStudy(evidence,job){
  const {study}=job;
  const row=(label,text,cls='')=>evidence.append(el('dt',label),el('dd',text,cls));
  row('实现类型',study.kind+' · 每段计时调用 '+study.calls+' 次');
  row('复验组合',study.baseline+' → '+(study.candidate||'未选出候选'));
  row('复验决策',study.decision||'尚无决策');
  const {audit,prior,outcome}=auditEvidence(job);
  if(audit){
    row('计时后复核','种子 '+audit.seed+' · 基线和候选均通过数值及输入不变检查');
    row('执行器摘要','SHA-256 · '+audit.runner);
    if(prior){
      row('选型对照','同设备、同模块摘要 · '+outcome+' · '+prior.study.selected+' → '+study.selected);
      row('上次复验任务',prior.id);
    }
  }
  for(const [id,samples] of Object.entries(study.rank_us)){
    const role=id===study.baseline?'基线':id===study.candidate?'入选':'备选';
    const median=[...samples].sort((a,b)=>a-b)[1];
    row('初筛 · '+role,id+' · 中位数 '+timing(median)+' μs\n'+samples.map(timing).join(' / ')+' μs');
  }
  for(const [id,error] of Object.entries(study.rejected))row('未通过',id+' · '+error,'caution');
  if(!study.profile){
    row('性能采集','本例无独立采集摘要','secondary');
    return;
  }
  row('性能采集','独立采集的任务耗时之和可能包含重叠区间，与复验计时分开统计。','secondary');
  for(const [key,label] of [['baseline','基线'],['candidate','候选']]){
    const p=study.profile[key];
    const counters=Object.entries(p.counters).map(([name,v])=>name+' '+number(v));
    const lines=[p.tasks+' 个任务 · 耗时合计 '+number(p.sum_us)+' μs',
      '最长任务 '+p.op_type+' · '+number(p.longest_us)+' μs'];
    if(counters.length)lines.push('最长任务计数器 · '+counters.join(' · '));
    row(label+'采集',lines.join('\n'));
  }
}
function showJob(j,op){
  $('job-name').textContent=j.op||'复验证据';
  const source=$('job-source');
  source.replaceChildren();
  if(Number.isInteger(j.pr)&&j.pr>0){
    const link=el('a','PR #'+j.pr+' ↗');
    link.href='https://github.com/Teeeio/advanced_compiler_agent/pull/'+j.pr;
    link.target='_blank';link.rel='noreferrer';
    source.append(link);
  }
  source.append(el('span',j.author||'提交人未记录'));
  $('job-date').textContent='更新于 '+when(j.updated);
  $('job-case').textContent=j.case||'用例未记录';
  $('job-progress').replaceChildren(badge(j.status,states),el('span','CPU 检查 · '+(cpu[j.cpu_check]||'未记录')));
  $('job-reason').textContent=j.reason||'';
  $('job-reason').hidden=!j.reason;
  const timings=$('timings');
  timings.replaceChildren();
  for(const [label,value,samples] of [['基线',j.baseline_us,j.baseline_samples],['候选',j.candidate_us,j.candidate_samples]]){
    const item=el('div',label+'中位数 (μs)');
    item.append(el('strong',timing(value)),el('small',Array.isArray(samples)&&samples.length?
      samples.length+' 次采样 · '+samples.join(' / ')+' μs':'无原始样本'));
    timings.append(item);
  }
  const diff=el('div','耗时变化');
  const us=j.candidate_us-j.baseline_us;
  diff.append(change(j),el('small',comparable(j)?
    (us>0?'增加 ':us<0?'减少 ':'相差 ')+number(Math.abs(us))+' μs':'未完成可比复验'));
  timings.append(diff);
  const evidence=$('job-evidence');
  evidence.replaceChildren();
  if(j.study)showStudy(evidence,j);
  if(j.guided_by)evidence.append(el('dt','本轮采用的历史策略'),el('dd',j.guided_by));
  for(const [label,value] of [
    ['团队申报',verdict[op?.sourceVerdict]],['运行环境',j.environment],['计时协议',j.protocol],
    ['提交版本',j.head],['任务编号',j.id],['事实编号',j.fact_id]
  ])evidence.append(el('dt',label),el('dd',value||'—'));
  $('job-knowledge').replaceChildren(badge(j.kb_status,knowledge),
    ...(data.verification?.facts||[]).filter(f=>f.run_id===j.id).map(f=>
      el('p',(f.kind==='strategy'?'已验证方法 · ':'实测记录 · ')+f.statement)),
    el('p','观测只适用于本设备和协议。方法需有跨任务证据，行为规则需人工审批。复验完成不代表正式验收。','secondary'));
  $('job-detail').showModal();
  $('job-detail').scrollTop=0;
}
function filter(){
  const q=$('search').value, owner=$('owner').value;
  visible=data.ops.filter(x=>{
    if(owner&&x.owner!==owner)return false;
    if(scope==='first'&&!first[x.id]||scope==='missing'&&!x.pending||
       scope==='issue'&&!(x.old||x.unit)||scope==='notes'&&!records(x.op).length)return false;
    return match(q,[x.op,x.feishuAlias,x.owner].join(' '))||
      data.byOp[x.op].cases.some(c=>match(q,c.name));
  });
  page=1;
  render();
}
$('scope').onclick=e=>{
  if(!e.target.dataset.id)return;
  scope=e.target.dataset.id;
  for(const b of $('scope').children)b.classList.toggle('on',b===e.target);
  filter();
};
$('owner').onchange=$('search').oninput=filter;
const toggles=document.querySelectorAll('[data-metric]');
function setMetric(key){
  metric=key;
  for(const button of toggles)button.setAttribute('aria-pressed',button.dataset.metric===key);
  render();
}
for(const b of toggles)b.onclick=()=>setMetric(b.dataset.metric);
$('prev').onclick=()=>{page--;render()};
$('next').onclick=()=>{page++;render()};

function render(){
  const rows=$('ops'), last=Math.max(1,Math.ceil(visible.length/pageSize));
  $('line-title').textContent=metric==='mfu'?'MFU 目标':'MBU 试算线';
  $('gap-title').textContent='清单 '+metric.toUpperCase()+' 差距（百分点）';
  $('counts-title').textContent='逐例 '+label();
  $('mfu-col').classList.toggle('focus-metric',metric==='mfu');
  $('mbu-col').classList.toggle('focus-metric',metric==='mbu');
  $('explain').textContent=metric==='mfu'?'严格超过目标值 · 清单过线不代表每例都过线':'沿用 MFU 阈值试算，不计入验收';
  const total=[0,0,0];
  for(const x of visible)tally(x).forEach((n,i)=>total[i]+=n);
  $('totals').replaceChildren('筛选内用例',counts(total));
  rows.replaceChildren();
  for(const x of visible.slice((page-1)*pageSize,page*pageSize)){
    const tr=el('tr'), name=el('td'), count=el('td'), flag=el('td');
    const cases=data.byOp[x.op].cases, n=measured(cases);
    name.append(el('button',x.op,'op'),el('span','#'+String(x.id).padStart(2,'0')+' · '+x.owner+' · 有耗时 '+n+'/'+cases.length,'owner'));
    name.append(el('span',dualCounts(x.op,cases),'owner'));
    const target=el('td','> '+x.target+'%','target');
    target.append(el('span',category[x.category],'owner'));
    const diff=el('td','','num gap-cell');
    diff.append(gap(x[metric],x.target));
    const track=el('div','','track'), values=tally(x);
    for(const value of values){
      const bar=el('i');
      bar.style.width=100*value/cases.length+'%';
      track.append(bar);
    }
    count.className='breakdown';
    count.append(counts(values),track);
    flag.className='original';
    flag.append(el('span',verdict[x.sourceVerdict],'tag'));
    const next=[first[x.id],x.pending&&'待补明细',x.unit&&'单位冲突',x.old&&'旧表结论不同'].filter(Boolean);
    const notes=records(x.op);
    if(next.length)flag.append(el('span',next.join(' · '),'owner caution'));
    if(notes.length)flag.append(el('span',notes.at(-1).status+' · '+notes.length+' 条跟进','owner'));
    tr.append(name,target);
    for(const key of ['mfu','mbu'])tr.append(el('td',pct(x[key]),'num'+(key===metric?' focus-metric':'')));
    tr.append(diff,count,flag,el('td','›','arrow'));
    tr.onclick=()=>showDetail(x);
    rows.append(tr);
  }
  if(!visible.length){
    const cell=el('td','没有匹配的算子，请调整筛选条件。');
    cell.colSpan=8;
    const row=el('tr');row.append(cell);rows.append(row);
  }
  $('counter').textContent=visible.length+' 个算子 · '+visible.reduce((n,x)=>n+data.byOp[x.op].cases.length,0)+' 条用例';
  $('page').textContent=page+' / '+last;
  $('next').disabled=page===last;
  $('prev').disabled=page===1;
  $('export').disabled=!visible.length;
}
function showDetail(x){
  current=x;
  const group=data.byOp[x.op],root='03-算子交付/'+x.op+'/';
  $('opname').textContent=x.op;
  $('who').textContent=x.owner+' · 原清单「'+verdict[x.sourceVerdict]+'」 · '+category[x.category]+' · MFU 目标 > '+x.target+'%';
  $('links').replaceChildren();
  for(const [label,path] of [['清单',root+'MANIFEST.yaml'],['报告',root+'验收报告.md'],[x.pending?'规格':'逐例来源',group.path]]){
    const link=el('a',label+' ↗');
    link.href=repository+'blob/'+data.commit+'/'+path.split('/').map(encodeURIComponent).join('/');
    link.target='_blank';link.rel='noreferrer';
    $('links').append(link);
  }
  const ctx=$('context');
  ctx.replaceChildren(el('p','飞书标记 '+(x.feishu==='-'?'无逐例统计':x.feishu)+(x.feishuAlias?'（'+x.feishuAlias+'）':'')+
    (x.old?' · 旧表为「'+verdict[x.old]+'」':'')+' · 清单正确性 '+(x.correct?'通过':'待复核')+' · 精度 '+(x.precision?'通过':'待复核')));
  if(x.note)ctx.append(el('p',x.note,'caution'));
  if(x.sourceVerdict==='exempt')ctx.append(el('p','豁免需另核评估报告和同输入下的 GPU 对照（加速比 ≥ 1.0×）。此处只比较性能线。','secondary'));
  ctx.append(el('p','原始记录说明　'+group.protocol,'secondary'));
  if(data.diagnostics?.[x.op])ctx.append(el('p','独立诊断显示一致次数与计划次数，仅核对计算结果，不计入 910 选型、经验入库或 950 验收。','secondary'));
  $('case-metric').value=metric;
  const summary=$('detail-summary');
  summary.replaceChildren();
  for(const key of current.id===11?['mfu','eventMfu','mbu']:['mfu','mbu']){
    const line=el('div','','summary-line');
    line.dataset.key=key;
    line.append(el('strong',({mfu:x.id===11?'连续 MFU':'MFU',eventMfu:'events MFU',mbu:'MBU 试算'})[key]+' > '+x.target+'%'));
    if(key!=='eventMfu'){
      const v=el('span','清单 '+pct(x[key])+'　');
      v.append(gap(x[key],x.target));
      if(x[key]!=null&&x[key]!==x.target)v.append(' 个百分点');
      line.append(v);
    }
    line.append(counts(tally(x,key)));
    summary.append(line);
  }
  $('case-filter').value='all';
  $('findcase').value=group.cases.some(c=>match($('search').value,c.name))?$('search').value:'';
  $('entry').reset();
  if(data.role==='editor'){
    $('workload').replaceChildren(new Option('选择本次登记的用例',''),...group.cases.map(c=>new Option(c.name,c.name)));
  }
  $('save-status').textContent='';
  showCases();
  showLog();
  $('detail').showModal();
  $('detail').scrollTop=0;
}
function showCases(){
  const group=data.byOp[current.op],event=current.id===11;
  for(const line of $('detail-summary').children)line.classList.toggle('selected',line.dataset.key===metric);
  const mode=$('case-filter').value;
  const cases=group.cases.filter(c=>{
    if(!match($('findcase').value,c.name))return false;
    const v=c[metric];
    return mode==='all'||(v==null?mode==='unknown':v>current.target?mode==='pass':mode==='short');
  });
  if(mode==='short')cases.sort((a,b)=>b[metric]-a[metric]);
  const diagnostics=data.diagnostics?.[current.op];
  $('case-title').textContent=(diagnostics?'950 历史数据与独立诊断':'950 历史数据')+' · '+cases.length+' / '+group.cases.length;
  const head=el('tr'), fields=['用例',event?'连续 μs':'耗时 μs',event?'连续 MFU':'MFU','MBU',label()+' 差距（百分点）'];
  if(event)fields.push('events μs','events MFU');
  if(diagnostics)fields.push('独立诊断');
  fields.push('说明');
  for(const f of fields)head.append(el('th',f,f==='用例'||f==='说明'?'':'num'));
  $('case-head').replaceChildren(head);
  $('cases').replaceChildren();
  for(const c of cases){
    const row=el('tr'), name=el('td',c.name), job=latestJob(current.op,c.name);
    const alias=data.aliases?.[current.op]?.[c.name];
    const diagnostic=diagnostics?.[c.name];
    const status=alias?'重复记录 · 见 '+alias.op+' / '+alias.case:'910 双种子'+dualStatus(job,diagnostic);
    if(job){
      const line=el('span','','owner');
      const open=el('button',[status,job.study?.decision].filter(Boolean).join(' · ')+' ›',
        job.status==='failed'?'text caution':'text');
      open.setAttribute('aria-label','查看复验证据 '+[current.op,c.name,status,job.id].join(' '));
      open.onclick=()=>showJob(job,current);
      line.append(open);
      name.append(line);
    }else name.append(el('span',status,'owner'));
    const ref=referenceStatus(current.op,c.name);
    if(ref)name.append(el('span','单次参考对拍'+ref,['出错','不一致','超时','已中断'].includes(ref)?'owner caution':'owner'));
    row.append(name,el('td',number(c.us),'num'),el('td',pct(c.mfu),'num'),el('td',pct(c.mbu),'num'));
    const diff=el('td','','num');
    diff.append(gap(c[metric],current.target));
    row.append(diff);
    if(event){
      const events=el('td',pct(c.eventMfu),'num events');
      events.append(gap(c.eventMfu,current.target));
      row.append(el('td',number(c.eventUs),'num'),events);
    }
    if(diagnostics)row.append(el('td',diagnosticText(diagnostic),'num'+(diagnostic&&diagnostic.status!=='matched'?' caution':'')));
    row.append(el('td',historyNote(c,diagnostic),c.us==null?'caution':'secondary'));
    for(let i=1;i<row.children.length;i++)row.children[i].dataset.label=fields[i];
    $('cases').append(row);

  }
  if(!cases.length){
    const row=el('tr'),cell=el('td','没有匹配的用例','secondary');
    cell.colSpan=fields.length;
    row.append(cell);
    $('cases').append(row);
  }
  $('cases').parentElement.parentElement.scrollTop=0;
}
$('findcase').oninput=showCases;
$('case-filter').onchange=showCases;
$('case-metric').onchange=()=>{
  setMetric($('case-metric').value);
  showCases();
  showLog();
};

function showLog(){
  const log=$('log'), entries=records(current.op).reverse();
  log.replaceChildren();
  if(!entries.length)log.append(el('p',data.role==='offline'?'离线快照不含在线跟进记录。':'暂无记录','secondary'));
  for(const r of entries){
    const box=el('article');
    box.append(el('strong',r.status+' · '+r.name),el('p',r.author+' · '+new Date(r.at).toLocaleString('zh-CN')+' · 精度'+r.accuracy,'secondary'));
    if(r.us!=null){
      const result=el('p',r.us+' μs · MFU '+pct(r.mfu)+' · MBU '+pct(r.mbu)+' · '+label()+' ');
      result.append(gap(r[metric],current.target));
      if(r[metric]!=null&&r[metric]!==current.target)result.append(' 个百分点');
      box.append(result);
    }
    box.append(el('p',[r.commit,r.environment,r.protocol].filter(Boolean).join(' · '),'secondary'),el('p',r.note));
    log.append(box);
  }
}
$('entry').onsubmit=async e=>{
  e.preventDefault();
  const form=e.currentTarget, submit=form.querySelector('button'), status=$('save-status');
  const record=Object.fromEntries(new FormData(form));
  record.op=current.op;
  for(const k of ['us','mfu','mbu'])record[k]=record[k]===''?null:Number(record[k]);
  submit.disabled=true;
  status.className='';
  status.textContent='正在保存…';
  try{
    const saved=await request('records',record);
    data.history.push(saved);
    $('refresh').textContent='同步记录';
    render();
    if(saved.op===current.op){
      form.reset();
      showLog();
      status.textContent='已保存，历史快照保持不变。';
    }
  }catch(err){
    status.className='error';status.textContent=err.message;
  }finally{submit.disabled=false}
};

$('export').onclick=()=>{
  const rows=[['算子','负责人','清单结论','清单MFU%','清单MBU%','初始MFU目标%（严格大于）','飞书标记','用例','历史耗时μs','历史MFU%','历史MBU%','events耗时μs','events MFU%','说明','来源','快照','跟进时间','记录人','进度','版本','环境','计时方法','精度','复测耗时μs','复测MFU%','复测MBU%','分析']];
  rows[0].push('清单分类','清单MFU减目标(百分点)','清单MBU同线试算差值(百分点)','历史MFU减目标(百分点)','历史MFU过线情况','历史MBU同线试算差值(百分点)','历史MBU试算过线情况','events MFU减目标(百分点)','复测MFU减目标(百分点)','复测MBU同线试算差值(百分点)');
  rows[0].push('910双种子状态','910实现类型','910复验决策','910基线μs','910候选μs','910选用实现','910复验任务','910更新时间','单次参考对拍','重复记录实际算子','重复记录对应用例','重复记录原始ID','独立诊断');
  rows[0].push('910计时后复核','910复核种子','910执行器SHA256','910上次同模块摘要复验任务','910上次选用实现','910同模块摘要选型对照');
  for(const x of visible){
    const group=data.byOp[x.op],notes=records(x.op);
    const diff=v=>v==null?'':+((v-x.target).toPrecision(12));
    const status=v=>v==null?'缺值':v>x.target?'过线':v===x.target?'压线未过':'未过';
    for(const c of group.cases){
      const alias=data.aliases?.[x.op]?.[c.name], diagnostic=data.diagnostics?.[x.op]?.[c.name];
      const common=[x.op,x.owner,verdict[x.sourceVerdict],x.mfu,x.mbu,x.target,x.feishu==='-'?'':x.feishu,c.name,c.us,c.mfu,c.mbu,c.eventUs,c.eventMfu,
        historyNote(c,diagnostic),group.path,data.commit];
      const follow=notes.filter(r=>r.name===c.name);
      const job=latestJob(x.op,c.name), study=job?.study;
      const {audit,prior,outcome}=auditEvidence(job);
      for(const r of follow.length?follow:[{}]){
        rows.push([...common,r.at,r.author,r.status,r.commit,r.environment,r.protocol,r.accuracy,r.us,r.mfu,r.mbu,r.note,
          category[x.category],diff(x.mfu),diff(x.mbu),diff(c.mfu),status(c.mfu),diff(c.mbu),status(c.mbu),diff(c.eventMfu),diff(r.mfu),diff(r.mbu),
          alias?'重复记录':dualStatus(job,diagnostic),study?.kind,study?.decision,job?.baseline_us,job?.candidate_us,study?.selected,job?.id,job?.updated,referenceStatus(x.op,c.name),
          alias?.op,alias?.case,alias?.id,diagnosticText(diagnostic),
          audit?'通过':'',audit?.seed,audit?.runner,prior?.id,prior?.study.selected,outcome]);
      }
    }
  }
  const quote=v=>{
    let s=String(v??'');
    if(typeof v==='string'&&(/^\s*[=+@-]/.test(s)||/^\d+\/\d+$/.test(s)))s="'"+s;
    return '"'+s.replaceAll('"','""')+'"';
  };
  const csv=rows.map(row=>row.map(quote).join(',')).join('\r\n');
  const link=el('a');
  link.href=URL.createObjectURL(new Blob(['\uFEFF',csv],{type:'text/csv;charset=utf-8'}));
  link.download='TileLang-用例-'+data.commit.slice(0,8)+'.csv';
  link.click();
  setTimeout(()=>URL.revokeObjectURL(link.href),1000);
};
if(embedded)start({...embedded,role:'offline',history:[]});
else $('signin').hidden=false;
