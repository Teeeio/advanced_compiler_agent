const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

// 只模拟台账实际用到的 DOM 接口，在 Node 中执行原始渲染、点击、同步与导出代码。
class Element {
  value = '';
  children = [];
  dataset = {};
  style = {};
  classList = {toggle() {}};
  parentElement = {before() {}, parentElement: {}};
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren(...nodes) { this.children = nodes; }
  add(option) { this.append(option); }
  setAttribute(name, value) { this[name] = value; }
  reset() {}
  click() { this.onclick?.(); }
  showModal() { this.open = true; }
}

function mount(embedded,next){
  const nodes = new Map();
  function get(id) {
    if (!nodes.has(id)) nodes.set(id, new Element());
    return nodes.get(id);
  }
  let csv;
  const context = {
    embedded, Option:Element, Blob, setTimeout() {},
    document:{createElement:()=>new Element(), getElementById:get, querySelectorAll:()=>[]},
    URL:{createObjectURL(blob) { csv=blob; return 'blob:test'; }},
    fetch:async()=>({ok:true, headers:{get:()=> 'application/json'}, json:async()=>next})
  };
  vm.runInNewContext(fs.readFileSync(path.join(__dirname,'../app.js'),'utf8'), context);
  async function download(){
    get('export').click();
    return (await csv.text()).trim().split('\r\n').map(line=>line.slice(1,-1).split('","'));
  }
  return {get,download};
}

test('逐例展示、证据和导出按算子和用例定位最近终态，单次参考不计入双种子', async () => {
  const study = {kind:'框架对照', calls:10, baseline:'v1', candidate:'v2',
    rank_us:{}, rejected:{}, selected:'v1', decision:'保留基线'};
  const job = {op:'Add', case:'a', status:'verified', protocol:'rank75-check193-abba-v1',
    id:'old', updated:'2026-01-01', study, baseline_us:10, candidate_us:12};
  const jobs = [job,
    {...job, id:'new', updated:'2026-01-02', status:'failed', study:null, reason:'初筛失败',
      baseline_us:null, candidate_us:null},
    {...job, id:'running', updated:'2026-01-03', status:'running'},
    {...job, id:'other', updated:'2026-01-04', protocol:'other'},
    {...job, id:'kept', case:'b'}, {...job, id:'separate', op:'Other'}];
  const statuses = ['matched','unchecked','error','mismatch','skipped','timeout','interrupted'];
  const cases = [...'abcdefgh'].map(name=>({name, us:42, mfu:89, mbu:98}));
  const embedded = {commit:'abc', ops:['Add','Other'].map((op,i)=>({op, id:i+1, owner:'test', target:90})),
    byOp:{Add:{cases, path:'add'}, Other:{cases:cases.slice(0,1), path:'other'}},
    aliases:{Add:{h:{op:'Other',case:'a',id:'other-1'}}},
    verification:{jobs, facts:[]},
    reference:{Add:Object.fromEntries(statuses.map((status,i)=>[cases[i].name,status]))}};
  const {get,download} = mount(embedded,{verification:{jobs:[job], facts:[]}});
  const first = get('ops').children[0];
  assert.match(first.children[0].children.at(-1).textContent, /通过 1\/7 · 失败 1 · 未测 5 · 另有重复记录 1/);
  assert.match(get('ops').children[1].children[0].children.at(-1).textContent, /通过 1\/1/);
  first.click();
  const names = get('cases').children.map(row=>row.children[0]);
  assert.equal(get('cases').children[0].children[4].children[0].textContent, '差 1');
  assert.match(names[0].children[0].children[0].textContent, /双种子失败/);
  names[0].children[0].children[0].click();
  assert.ok(get('job-detail').open);
  assert.equal(get('job-reason').textContent, '初筛失败');
  assert.match(names[1].children[0].children[0].textContent, /通过 · 保留基线/);
  names[1].children[0].children[0].click();
  assert.equal(get('job-case').textContent, 'b');
  assert.match(names[2].children[0].textContent, /未测/);
  const labels = ['一致','未核对','出错','不一致','已跳过','超时','已中断'];
  labels.forEach((label,i)=>assert.equal(names[i].children[1].textContent,'单次参考对拍'+label));
  assert.equal(names[7].children.length,1);
  assert.match(names[7].children[0].textContent,/重复记录 · 见 Other \/ a/);

  const [headers,...rows] = await download();
  assert.equal(rows.length,9);
  assert.ok(rows.every(row=>row.length===headers.length));
  const column = title=>rows.map(row=>row[headers.indexOf(title)]);
  assert.deepEqual(column('910双种子状态').slice(0,3), ['失败','通过','未测']);
  assert.deepEqual(column('910复验任务').slice(0,3), ['new','kept','']);
  assert.equal(column('910选用实现')[1], 'v1');
  assert.deepEqual(column('单次参考对拍'), [...labels,'','']);
  assert.equal(column('重复记录原始ID')[7],'other-1');
  assert.equal(column('910双种子状态')[7],'重复记录');
  assert.equal(column('910复验任务')[7],'');
  assert.ok(column('历史MFU减目标(百分点)').every(value=>value==='-1'));

  await get('refresh').onclick();
  const updated = get('ops').children[0];
  assert.match(updated.children[0].children.at(-1).textContent, /通过 1\/8 · 未测 7/);
  updated.click();
  assert.equal(get('cases').children[0].children[0].children.length, 1);
});

test('独立诊断仅按算子和用例展示，不计入双种子选型、入库或 950 过线', async () => {
  const cases = [...'abcde'].map(name=>({name, us:name==='a'?null:20, mfu:86, mbu:97}));
  const job = {op:'FFT',case:'b',status:'verified',protocol:'rank75-check193-abba-v1',id:'keep',
    updated:'2026-01-02',baseline_us:10,candidate_us:8,
    study:{kind:'框架对照',calls:1,baseline:'v1',candidate:'v2',selected:'v2',decision:'保留候选',
      rank_us:{},rejected:{}}};
  const diagnostics = {
    FFT:{
      a:{kind:'FFT',status:'matched',matched:4,total:4},
      b:{kind:'FFT',status:'mismatch',matched:3,total:4},
      c:{kind:'FFT',status:'error',matched:0,total:4},
      d:{kind:'FFT',status:'incomplete',matched:1,total:4}
    },
    GLA:{a:{kind:'FLA',status:'matched',matched:2,total:2}}
  };
  const verification = {jobs:[job],facts:[]};
  const snapshot = {commit:'abc',ops:[{id:11,op:'FFT',owner:'test',target:90},{id:2,op:'GLA',owner:'test',target:90}],
    byOp:{FFT:{cases,path:'fft'},GLA:{cases:cases.slice(0,1),path:'gla'}},
    reference:{GLA:{a:'skipped'}},verification,diagnostics};
  const {get,download} = mount(snapshot,{verification,diagnostics:{GLA:{a:{kind:'FLA',status:'error',matched:1,total:2}}}});
  const [fft,gla] = get('ops').children;
  assert.match(fft.children[0].children.at(-1).textContent,/通过 1\/5 · 暂无选型记录 4 · 独立诊断一致 1\/4/);
  assert.match(gla.children[0].children.at(-1).textContent,/通过 0\/1 · 暂无选型记录 1 · 独立诊断一致 1\/1/);
  assert.equal(get('study-counts').children[0].textContent,'1 个用例');
  assert.match(get('study-counts').children[2].textContent,/保留候选 1/);
  assert.equal(get('job-score').children[3].children[0].textContent,0);
  fft.click();
  const labels = ['FFT · 一致 4/4','FFT · 不一致（匹配 3/4）','FFT · 出错（匹配 0/4）','FFT · 未完成（匹配 1/4）',''];
  const head = get('case-head').children[0].children;
  assert.equal(head[7].textContent,'独立诊断');
  for(const [i,row] of get('cases').children.entries()){
    assert.equal(row.children.length,head.length);
    assert.equal(row.children[7].dataset.label,'独立诊断');
    assert.equal(row.children[7].textContent,labels[i]);
    assert.equal(row.children[4].children[0].textContent,'差 4');
  }
  assert.equal(get('cases').children[0].children.at(-1).textContent,'950 历史耗时缺失');
  gla.click();
  const row = get('cases').children[0].children;
  assert.equal(row[5].textContent,'FLA · 一致 2/2');
  assert.match(row[0].children[0].textContent,/暂无选型记录/);
  assert.equal(row[0].children[1].textContent,'单次参考对拍已跳过');
  const [headers,...rows] = await download();
  const column = title=>rows.map(r=>r[headers.indexOf(title)]);
  assert.ok(rows.every(r=>r.length===headers.length));
  assert.deepEqual(column('独立诊断'),[...labels,'FLA · 一致 2/2']);
  assert.deepEqual(column('910复验任务'),['','keep','','','','']);
  assert.deepEqual(column('910选用实现'),['','v2','','','','']);
  assert.deepEqual(column('910双种子状态'),['暂无选型记录','通过','暂无选型记录','暂无选型记录','未测','暂无选型记录']);
  assert.ok(column('历史MFU过线情况').every(v=>v==='未过'));
  await get('refresh').onclick();
  get('ops').children[0].click();
  assert.ok(get('case-head').children[0].children.every(h=>h.textContent!=='独立诊断'));
  get('ops').children[1].click();
  assert.equal(get('cases').children[0].children[5].textContent,'FLA · 出错（匹配 1/2）');
});
