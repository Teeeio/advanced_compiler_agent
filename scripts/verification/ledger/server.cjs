// Node.js 18+，仅依赖内置模块。运行数据与发布目录分开。
const fs = require('node:fs');
const http = require('node:http');
const path = require('node:path');
const {randomBytes, timingSafeEqual} = require('node:crypto');
const {isIPv4} = require('node:net');

const read = file => fs.readFileSync(path.join(__dirname,file),'utf8');
const snapshot = JSON.parse(read('data/base.json'));
snapshot.reference = JSON.parse(read('data/reference.json'));
snapshot.diagnostics = JSON.parse(read('data/diagnostics.json'));
snapshot.aliases = JSON.parse(read('data/aliases.json'));
for (const name of ['extra-team','extra-cases']) Object.assign(snapshot.byOp,JSON.parse(read('data/'+name+'.json')));
const index = read('index.html').replace('/*STYLE*/',()=>read('style.css')).replace('/*CLIENT*/',()=>read('app.js'));
if (process.argv[2]==='--export') {
  const json=JSON.stringify(snapshot).replaceAll('<','\\u003c');
  fs.writeFileSync(process.argv[3],index.replace('/*DATA*/null',()=>json));
  process.exit(0);
}
const host=process.env.LEDGER_HOST||'127.0.0.1';
if(!isIPv4(host)||! /^(127\.0\.0\.1$|10\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.)/.test(host)) throw Error('请绑定回环地址或指定的内网 IPv4 地址');
const port=Number(process.env.LEDGER_PORT||8765);
const dir=path.resolve(process.env.LEDGER_HOME||path.join(__dirname,'..','ledger-state'));
fs.mkdirSync(dir,{recursive:true,mode:0o700});
const file=path.join(dir,'records.jsonl');
const keys=path.join(dir,'access.json');
const verification=path.join(dir,'verification.json');
const worker=path.join(dir,'worker.json');
const claimed=path.join(dir,'claimed.json');
const inbox=path.join(dir,'inbox');
const key=()=>randomBytes(24).toString('base64url');
if(!fs.existsSync(keys)) fs.writeFileSync(keys,JSON.stringify({editor:key(),reader:key()},null,2),{mode:0o600});
const tokens=Object.entries(JSON.parse(fs.readFileSync(keys,'utf8')));
const history=fs.existsSync(file)?fs.readFileSync(file,'utf8').split('\n').filter(Boolean).map(line=>JSON.parse(line)):[];
const cases=new Map(Object.entries(snapshot.byOp).map(([op,d])=>[op,new Set(d.cases.map(c=>c.name))]));

function validate(input) {
  const {op,name,author,status,commit,environment,protocol,accuracy,us,mfu,mbu,note}=input;
  if(!cases.get(op)?.has(name)) return '用例不在当前快照中';
  if(!['已复测','待优化','待复核','阻塞'].includes(status)||!['通过','未通过','未验证'].includes(accuracy)) return '请选择状态和精度结论';
  if(![author,commit,environment,protocol,note].every(v=>typeof v==='string'&&v.length<=1200)||!author.trim()||!note.trim()) return '请填写记录人和备注';
  if(![us,mfu,mbu].every(n=>n===null||(Number.isFinite(n)&&n>=0))||us===0) return '请检查耗时和百分数';
  if([us,mfu,mbu].some(n=>n!==null)||status==='已复测') {
    if(!us||![commit,environment,protocol].every(v=>v.trim()))return '复测数据需附代码版本、环境、计时方式和耗时';
  }
  return {op,name,author,status,commit,environment,protocol,accuracy,us,mfu,mbu,note,at:new Date().toISOString()};
}
// 请求体读完才读取券。核验、消费和落盘之间不让出事件循环。
function handleWorker(claim,authorized,body,reply) {
  const ticketFile=claim?worker:claimed;
  if(!fs.existsSync(ticketFile))return reply(401,'任务券无效或已过期');
  const ticket=JSON.parse(fs.readFileSync(ticketFile,'utf8'));
  if(!/^[a-f0-9]{64}$/i.test(ticket.token)||!authorized(ticket.token)||
     !Number.isFinite(ticket.expires)||ticket.expires<=Date.now()){
    return reply(401,'任务券无效或已过期');
  }
  if(claim){
    if(fs.existsSync(claimed))return reply(409,'已有任务执行中');
    fs.renameSync(worker,claimed);
    return reply(200,{jobs:ticket.jobs});
  }
  const {device,environment,results}=JSON.parse(body)||{};
  const pending=new Map(ticket.jobs.map(j=>[j.id,j]));
  if(!device||device!==ticket.device||typeof environment!=='string'||!environment||!Array.isArray(results)||
     !results.length||results.length!==ticket.jobs.length||pending.size!==results.length){
    return reply(400,'设备、环境或任务集合不匹配');
  }
  const accepted=[];
  for(const result of results){
    const {id,head,sha256,cpu_check,baseline_samples,candidate_samples,error}=result||{};
    const job=pending.get(id);
    if(!job||!head||!sha256||job.head!==head||job.sha256!==sha256||
       !['passed','failed','not_run'].includes(cpu_check)||typeof error!=='string'||
       !Array.isArray(baseline_samples)||!Array.isArray(candidate_samples)){
      return reply(400,'任务标识、版本或摘要不匹配');
    }
    pending.delete(id);
    const entry={id,head,sha256,cpu_check,baseline_samples,candidate_samples,error};
    if(ticket.protocol==='rank75-check193-abba-v1')entry.study=result.study;
    accepted.push(entry);
  }
  fs.mkdirSync(inbox,{recursive:true,mode:0o700});
  const name=randomBytes(16).toString('hex');
  const temp=path.join(inbox,name+'.tmp');
  fs.writeFileSync(temp,JSON.stringify({device,environment,results:accepted}),{flag:'wx',mode:0o600});
  fs.renameSync(temp,path.join(inbox,name+'.json'));
  fs.unlinkSync(claimed);
  reply(201,{accepted:true});
}
const page=Buffer.from(index);
const server=http.createServer(async (req,res)=>{
  res.setHeader('Cache-Control','no-store');
  res.setHeader('Content-Security-Policy',"default-src 'none'; connect-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'");
  res.setHeader('Referrer-Policy','no-referrer');
  res.setHeader('X-Content-Type-Options','nosniff');
  const reply=(code,obj)=>{res.writeHead(code,{'Content-Type':'application/json; charset=utf-8'});res.end(JSON.stringify(obj))};
  if(req.method==='GET'&&req.url==='/'){
    res.writeHead(200,{'Content-Type':'text/html; charset=utf-8'});res.end(page);return;
  }
  const claim=req.url==='/api/verification/claim';
  const task=claim||req.url==='/api/verification/finish';
  if(!task&&!['/api/snapshot','/api/records'].includes(req.url))return reply(404,'未找到');
  const auth=Buffer.from(req.headers.authorization||'');
  const authorized=token=>{
    const expected=Buffer.from('Bearer '+token);
    return auth.length===expected.length&&timingSafeEqual(auth,expected);
  };
  try{
    if(!task){
      const role=tokens.find(([,token])=>authorized(token))?.[0];
      if(!role)return reply(401,'访问码无效');
      if(req.url==='/api/snapshot'&&req.method==='GET'){
        const state=fs.existsSync(verification)?JSON.parse(fs.readFileSync(verification,'utf8')):{jobs:[],facts:[]};
        return reply(200,{...snapshot,role,history,verification:state});
      }
      if(req.url!=='/api/records'||req.method!=='POST')return reply(405,'方法不支持');
      if(role!=='editor')return reply(403,'只读访问码不能写入');
    }else if(req.method!=='POST')return reply(405,'方法不支持');
    const chunks=[];
    let limit=32768;
    if(req.url==='/api/verification/finish'&&fs.existsSync(claimed)){
      const batch=JSON.parse(fs.readFileSync(claimed,'utf8'));
      if(batch.protocol==='rank75-check193-abba-v1'&&authorized(batch.token))limit=512*1024;
    }
    let size=0;
    for await(const part of req){
      size+=part.length;
      if(size>limit)return reply(413,'请求体过长');
      chunks.push(part);
    }
    const body=Buffer.concat(chunks).toString('utf8');
    if(task)return handleWorker(claim,authorized,body,reply);
    if(body.length>16384)return reply(413,'记录过长');
    const item=validate(JSON.parse(body)||{});
    if(typeof item==='string')return reply(400,item);
    fs.appendFileSync(file,JSON.stringify(item)+'\n',{mode:0o600});
    history.push(item);
    reply(201,item);
  }catch(err){
    if(err instanceof SyntaxError)return reply(400,'无效 JSON');
    console.error('台账请求失败',err.code||err.name);reply(500,'操作失败，请检查服务器日志');
  }
});
server.listen(port,host,()=>console.log('台账 http://'+host+':'+server.address().port+'  访问码文件 '+keys));
