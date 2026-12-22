const test = require('node:test');
const assert = require('node:assert/strict');
const {spawn} = require('node:child_process');
const {randomBytes} = require('node:crypto');
const {once} = require('node:events');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const {createInterface} = require('node:readline');

test('台账 HTTP 接口', async t => {
  const home = fs.mkdtempSync(path.join(os.tmpdir(), 'ledger-api-'));
  const entry = path.resolve(__dirname, '../server.cjs');
  let child, url;
  async function start() {
    child = spawn(process.execPath, [entry], {
      cwd: home, windowsHide: true, stdio: ['ignore', 'pipe', 'inherit'],
      env: {LEDGER_HOME: home, LEDGER_HOST: '127.0.0.1', LEDGER_PORT: '0'}
    });
    for await (const line of createInterface({input: child.stdout})) {
      const address = line.match(/http:\/\/127\.0\.0\.1:\d+/);
      if (address) return address[0];
    }
    assert.fail('台账进程未返回监听地址');
  }
  async function stop() {
    if (child.exitCode === null && child.signalCode === null) {
      child.kill();
      await once(child, 'exit');
    }
  }
  t.after(async () => {
    await stop();
    fs.rmSync(home, {recursive: true, force: true});
  });

  url = await start();
  const {reader, editor} = JSON.parse(fs.readFileSync(path.join(home, 'access.json'), 'utf8'));
  async function api(code, token, record) {
    const headers = token ? {Authorization: 'Bearer ' + token} : {};
    const res = record === undefined
      ? await fetch(url + '/api/snapshot', {headers})
      : await fetch(url + '/api/records', {
          method: 'POST', headers: {...headers, 'Content-Type': 'application/json'}, body: JSON.stringify(record)
        });
    const data = await res.json();
    assert.equal(res.status, code);
    return data;
  }

  await t.test('缺少访问码和访问码错误都返回 401', async () => {
    await api(401);
    await api(401, 'wrong-token');
  });

  await t.test('快照含 75 个算子及 804 个可定位的用例', async () => {
    const {role, commit, ops, byOp, history, verification, reference, aliases} = await api(200, reader);
    const repeated=Object.entries(aliases).flatMap(([op,group])=>Object.entries(group).map(([name,a])=>[op,name,a]));
    assert.equal(repeated.length,14);
    for(const [op,name,a] of repeated){
      assert.ok(byOp[op].cases.some(c=>c.name===name));
      assert.ok(byOp[a.op].cases.some(c=>c.name===a.case));
      assert.equal(reference[op]?.[name],undefined);
      assert.equal(aliases[a.op]?.[a.case],undefined);
    }
    const entries = Object.entries(reference).flatMap(([op, cases]) => Object.keys(cases).map(c => [op,c]));
    assert.equal(entries.length, 578);
    for (const [op,c] of entries) assert.ok(byOp[op].cases.some(row => row.name === c));
    assert.equal(role, 'reader');
    assert.deepEqual(history, []);
    assert.deepEqual(verification, {jobs: [], facts: []});
    assert.equal(commit, '2af1579608ac722e0ff2a75e0c239ae6b305c2b0');
    const delta = byOp.DeltaNetFwdOp.cases;
    assert.equal(delta.length, 18);
    assert.equal(delta.reduce((sum, c) => sum + c.us, 0).toFixed(3), '2027.341');
    assert.equal(byOp.RMSNormFwdOp.cases.filter(c=>c.reason?.includes('耗时标准差')).length, 4);
    assert.equal(byOp.DSADenseFwdOp.cases.filter(c=>c.reason?.includes('733.354')).length, 2);
    assert.equal(ops.length, 75);
    assert.deepEqual(ops.map(o => o.op).sort(), Object.keys(byOp).sort());
    assert.deepEqual(['direct', 'exempt', 'failed'].map(v => ops.filter(o => o.sourceVerdict === v).length), [7, 32, 36]);
    let total = 0;
    for (const [op, group] of Object.entries(byOp)) {
      assert.ok(group.path && group.protocol && group.cases.length, op);
      const names = group.cases.map(c => c.name);
      assert.equal(new Set(names).size, names.length, op);
      for (const c of group.cases) {
        assert.ok(c.name.trim(), op);
        assert.ok([c.mfu, c.mbu, c.us].every(v => v === null || (Number.isFinite(v) && v >= 0)), op);
        assert.notEqual(c.us, 0, op);
      }
      total += names.length;
    }
    assert.equal(total, 804);
  });

  const record = {
    op: 'RMSNormFwdOp', name: 'llama-8b-prefill-float16', author: '接口测试',
    status: '已复测', commit: 'test-only', environment: '临时测试环境', protocol: '模拟计时',
    accuracy: '通过', us: 14.5, mfu: 0.61, mbu: 144.8, note: '测试数据，不代表实测'
  };
  await t.test('只读写入返回 403，编辑者提交无效数据返回 400 且不落库', async () => {
    await api(403, reader, record);
    for (const change of [{name: 'missing'}, {us: 0}, {protocol: ''}, {mbu: -1}]) {
      await api(400, editor, {...record, ...change});
    }
    const snapshot = await api(200, editor);
    assert.equal(snapshot.role, 'editor');
    assert.deepEqual(snapshot.history, []);
  });

  await t.test('有效记录写入后可读，重启后原访问码与完整记录均保留', async () => {
    const saved = await api(201, editor, record);
    assert.ok(Number.isFinite(Date.parse(saved.at)));
    assert.deepEqual(saved, {...record, at: saved.at});
    assert.deepEqual((await api(200, reader)).history, [saved]);
    await stop();
    url = await start();
    assert.deepEqual((await api(200, editor)).history, [saved]);
    assert.deepEqual((await api(200, reader)).history, [saved]);
  });

  const stateFile=path.join(home,'verification.json');
  const available=path.join(home,'worker.json');
  const claimed=path.join(home,'claimed.json');
  const inbox=path.join(home,'inbox');
  const jobs=['a','b'].map(id=>({id,head:id.repeat(40),sha256:id.repeat(64),source:'private-test-source-'+id}));
  const token=randomBytes(32).toString('hex');
  const ticket={token,expires:Date.now()+120000,jobs,device:'Ascend910B2C'};
  const state={jobs:[{id:'a',status:'queued'}],facts:[]};
  const batch={
    device:ticket.device,environment:'临时测试',
    results:jobs.map(({id,head,sha256})=>({
      id,head,sha256,cpu_check:'passed',baseline_samples:[1,2,3],candidate_samples:[2,3,4],error:''
    })).reverse()
  };
  async function task(route,auth=token,body,method='POST') {
    const res=await fetch(url+'/api/verification/'+route,{
      method,headers:{Authorization:'Bearer '+auth,'Content-Type':'application/json'},
      body:typeof body==='string'?body:JSON.stringify(body)
    });
    const text=await res.text();
    assert.ok(![token,editor,reader].some(value=>text.includes(value)),'接口泄露了访问码');
    return {status:res.status,data:JSON.parse(text)};
  }
  await t.test('领取和完成只认短时券，过期、错券和越权调用均拒绝',async()=>{
    assert.equal((await task('claim')).status,401);
    fs.writeFileSync(stateFile,JSON.stringify(state));
    fs.writeFileSync(available,JSON.stringify({...ticket,expires:Date.now()-1}));
    assert.equal((await task('claim')).status,401);
    fs.writeFileSync(available,JSON.stringify(ticket));
    await api(401,token);
    await api(401,token,record);
    for(const auth of [reader,editor,randomBytes(32).toString('hex')]){
      assert.equal((await task('claim',auth)).status,401);
    }
    assert.equal((await task('claim',token,undefined,'GET')).status,405);
    assert.equal((await task('finish',token,batch)).status,401);
    assert.equal((await task('claim',token,'中'.repeat(11000))).status,413);
    assert.ok(fs.existsSync(available)&&!fs.existsSync(claimed));
    const snap=await api(200,reader);
    assert.deepEqual(snap.verification,state);
    assert.ok(!JSON.stringify(snap).includes(token));
  });
  await t.test('并发领取只有一份成功，重启后保留原券且无法再领取',async()=>{
    const both=await Promise.all([task('claim'),task('claim')]);
    assert.deepEqual(both.map(r=>r.status).sort(),[200,401]);
    assert.deepEqual(both.find(r=>r.status===200).data,{jobs});
    assert.ok(!fs.existsSync(available));
    assert.ok(JSON.parse(fs.readFileSync(claimed,'utf8')).token===token);
    await stop();
    url=await start();
    assert.equal((await task('claim')).status,401);
    state.jobs[0].status='running';
    fs.writeFileSync(stateFile,JSON.stringify(state));
    assert.deepEqual((await api(200,editor)).verification,state);
  });
  await t.test('错设备、缺项、重复项、错版本和错摘要均不进入收件箱，也不消费有效券',async()=>{
    fs.writeFileSync(claimed,JSON.stringify({...ticket,expires:Date.now()-1}));
    assert.equal((await task('finish',token,batch)).status,401);
    fs.writeFileSync(claimed,JSON.stringify(ticket));
    assert.equal((await task('finish',editor,batch)).status,401);
    assert.equal((await task('finish',token,'{')).status,400);
    assert.equal((await task('finish',token,' '.repeat(32769))).status,413);
    const [a,b]=batch.results;
    for(const invalid of [
      {device:'wrong'},{environment:null},{results:[a]},{results:[a,b,b]},{results:[b,b]},
      {results:[a,{...b,id:'unknown'}]},{results:[a,{...b,head:a.head}]},
      {results:[a,{...b,sha256:a.sha256}]}
    ]){
      assert.equal((await task('finish',token,{...batch,...invalid})).status,400);
    }
    assert.ok(fs.existsSync(claimed));
    assert.ok(!fs.existsSync(inbox)||!fs.readdirSync(inbox).length);
  });
  await t.test('并发回传仅落一份，完整保留逆序结果，禁止重复提交和自动发布',async()=>{
    const payload=JSON.stringify({...batch,token,results:batch.results.map(r=>({...r,source:'private',token}))});
    const exact=payload+' '.repeat(32768-Buffer.byteLength(payload));
    const both=await Promise.all([task('finish',token,exact),task('finish',token,exact)]);
    assert.deepEqual(both.map(r=>r.status).sort(),[201,401]);
    assert.deepEqual(both.find(r=>r.status===201).data,{accepted:true});
    assert.equal((await task('finish',token,batch)).status,401);
    assert.ok(!fs.existsSync(claimed));
    const files=fs.readdirSync(inbox);
    assert.equal(files.length,1);
    assert.match(files[0],/^[a-f0-9]{32}\.json$/);
    const saved=fs.readFileSync(path.join(inbox,files[0]),'utf8');
    assert.ok(!saved.includes(token));
    assert.deepEqual(JSON.parse(saved),batch);
    assert.deepEqual((await api(200,reader)).verification,state);
  });
  await t.test('多用例凭证单独扩容，保留筛选样本和诊断字段', async()=>{
    const entry={...ticket,protocol:'rank75-check193-abba-v1'};
    fs.writeFileSync(available,JSON.stringify(entry));
    assert.equal((await task('claim')).status,200);
    const body={...batch, results:batch.results.map(r=>({...r,study:{
      calls:10,candidate:'b',rank_us:{a:[5,5,6],b:[3,4,3]},rejected:{}
    }}))};
    const msg=JSON.stringify(body)+' '.repeat(34000);
    assert.equal((await task('finish',reader,msg)).status,413);
    assert.equal((await task('finish',token,' '.repeat(512*1024+1))).status,413);
    assert.equal((await task('finish',token,msg)).status,201);
    assert.ok(fs.readdirSync(inbox).some(f=>fs.readFileSync(path.join(inbox,f),'utf8')===JSON.stringify(body)));
  });
});
