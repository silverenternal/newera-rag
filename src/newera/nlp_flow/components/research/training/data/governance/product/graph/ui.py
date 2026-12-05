"""Static local audit interface. Dynamic values are inserted as text, never HTML."""

from __future__ import annotations

import base64
import hashlib

STYLE = """
:root{font:15px/1.55 system-ui,-apple-system,sans-serif;color:#17252a;background:#f4f7f5}
*{box-sizing:border-box}body{margin:0}header{background:#102c2c;color:#fff;padding:20px 28px}
header .wrap{max-width:1180px;margin:auto;display:flex;align-items:center;justify-content:space-between;gap:18px}
h1,h2,h3,p{margin:0}h1{font-size:21px;letter-spacing:.02em}h2{font-size:19px}h3{font-size:15px}
.muted{color:#62756f}.on-dark{color:#bed2cb}.badge{border:1px solid #6da797;color:#d9f6e9;border-radius:50px;padding:5px 10px;font-size:12px}
main{max-width:1180px;margin:24px auto;padding:0 24px;display:grid;grid-template-columns:300px minmax(0,1fr);gap:20px}
.stack{display:grid;align-content:start;gap:16px}.card{background:#fff;border:1px solid #dce7e1;border-radius:12px;padding:20px;box-shadow:0 3px 14px #163d2c08}
.card h2{margin-bottom:7px}.card p{margin:5px 0 14px}.field{display:block;font-weight:650;margin:12px 0 6px}
input,textarea,select{width:100%;border:1px solid #b9cdc2;border-radius:7px;padding:10px;font:inherit;color:#17252a;background:#fff}
input[type=checkbox]{width:auto}
textarea{min-height:90px;resize:vertical}input:focus,textarea:focus,select:focus,button:focus{outline:3px solid #88c5ac;outline-offset:2px}
button{border:0;border-radius:7px;background:#176d56;color:#fff;padding:9px 14px;font:inherit;font-weight:650;cursor:pointer}
button:hover{background:#10543f}button:disabled{opacity:.55;cursor:wait}.secondary{background:#eaf3ee;color:#17563f}
.row{display:flex;gap:8px;flex-wrap:wrap;margin-top:12px}.row input{flex:1;min-width:150px}.subtle{font-size:13px}
.status{padding:10px 12px;background:#eef7f1;border-radius:7px;color:#24553f;overflow-wrap:anywhere}
.warn{background:#fff7e5;color:#715312}.results{display:grid;gap:12px;margin-top:16px}.hit{border:1px solid #e0eae3;border-radius:9px;padding:14px}
.hit-title{overflow-wrap:anywhere;font-weight:700}.meta{font-size:12px;color:#536d60;overflow-wrap:anywhere}
pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f3f6f4;border-radius:7px;padding:12px;max-height:280px;overflow:auto;font:13px/1.55 ui-monospace,monospace}
.empty{padding:24px;border:1px dashed #c4d8cc;border-radius:9px;color:#657b6e;text-align:center}.hidden{display:none}
.mini{font-size:12px;margin-top:5px}.out{max-height:380px}.pill{font-size:12px;color:#24644f;background:#e8f4ed;padding:3px 7px;border-radius:4px}
#scope-results ul{list-style:none;margin:0;padding:0;display:grid;gap:9px}#scope-results label{display:flex;align-items:flex-start;gap:8px;min-width:0}
.review-dialog{color:var(--text);background:var(--panel,#fff);border:1px solid var(--line,#ccc);border-radius:12px;width:min(860px,92vw);max-height:88vh;overflow:auto;padding:24px}
.review-dialog::backdrop{background:#000b}.review-dialog ol{max-height:45vh;overflow:auto;padding-inline-start:1.5rem}.review-dialog li{margin-block:1rem}.review-dialog label{display:block;margin-block:.75rem}.review-dialog th,.review-dialog td{padding:.35rem .65rem;text-align:left}.review-dialog pre{white-space:pre-wrap}
#scope-results input[type=checkbox]{width:auto;flex:none;margin:4px 0 0;padding:0}#scope-results span{min-width:0;overflow-wrap:anywhere}
.history-item{display:grid;gap:5px;border-top:1px solid #dce7e1;padding:9px 0}.history-item span{overflow-wrap:anywhere;font-size:12px}
.source-table{overflow:auto;max-height:360px;margin-top:8px}
.source-table td{white-space:pre-wrap;min-width:60px}
.source-table th{font-size:.78rem;color:#53685c;text-align:center}
.source-table .cell-choice{display:block;width:100%;padding:4px 6px;text-align:left;color:inherit;background:transparent;border:1px solid transparent;font-weight:500;white-space:pre-wrap}
.source-table .cell-choice:hover,.source-table .cell-choice:focus-visible,.source-table .cell-choice[aria-pressed="true"]{border-color:#42876b;background:#e4f4eb}
.source-table .cell-match{background:#fff6d9}
.scan-page-map{position:relative;width:60px;height:78px;border:1px solid #a9b7b0;background:#fafcfb;margin:8px 0}
.scan-page-map span{position:absolute;border:1px solid #42876b;background:#d9efe3}
.scan-page-map span:last-child{border-color:#2e694e;background:#70b795}
.extraction-checklist{display:grid;gap:4px;padding-left:20px}
.evidence-step{scroll-margin-top:16px}
.journey{grid-column:1/-1}.journey-links{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:8px;margin-top:14px}
.journey-links a{display:block;padding:10px 12px;border:1px solid #c7ddd1;border-radius:8px;background:#f8fbf9;color:#17563f;text-decoration:none;font-weight:650}
.journey-links a:hover,.journey-links a:focus{background:#eaf3ee;outline:2px solid #88c5ac;outline-offset:2px}
.graph-scroll{max-height:480px;overflow:auto;border:1px solid #dce7e1;border-radius:8px;background:#f8fbf9}
.graph-scroll svg{display:block;min-width:760px}.graph-edge line{stroke:#91ac9d;stroke-width:2}.graph-edge text{fill:#426457;font:11px system-ui}
.graph-node rect{fill:#fff;stroke:#8eb7a1;stroke-width:1.5}.graph-node text{fill:#173c2d;font:12px system-ui}
.graph-node,.graph-edge{cursor:pointer}.graph-node.selected rect{stroke:#0c7650;stroke-width:3;fill:#dff3e8}
.graph-edge.selected line{stroke:#0c7650;stroke-width:3}.graph-heading{fill:#60796c;font:12px system-ui;font-weight:700}
.graph-node:focus,.graph-edge:focus{outline:none}.graph-node:focus rect{stroke:#11593c;stroke-width:3}
.graph-edge:focus line{stroke:#11593c;stroke-width:4}
@media(max-width:760px){main{grid-template-columns:1fr;padding:0 14px;margin:14px auto}header{padding:16px}header .wrap{align-items:start}.card{padding:16px}}
"""

SCRIPT = r"""
'use strict';
const $ = id => document.getElementById(id);
const state = {baseline:null, ref:null, hits:[], candidate:null, snapshot:null, importPreview:null,
  bundleClaims:[], bundleSpans:[]};
const SESSION_TASK_IDS_KEY = 'newera-governance-task-identities-v1';
const SESSION_TASK_IDS_SCHEMA = 'newera-session-task-identities-v2';
const SESSION_TASK_ID_FIELDS = ['query-id','publication-id','candidate-id','candidate-receipt','scope-check-id',
  'scope-run','index-preflight-id','index-publication-id','import-preview-id','import-commit-id',
  'coverage-job-id','coverage-resume-id','catalog-job-id','catalog-quarantine-id'];
let pendingSnapshotBinding=null;
function validSessionDatasetId(value){return typeof value==='string'&&value.length>0&&value.length<=128
  &&!/[\u0000-\u001f\u007f]/.test(value)&&value.trim()===value;}
function validSessionSnapshotId(value){return typeof value==='string'&&/^urn:newera:snapshot:[0-9a-f]{64}$/.test(value);}
function sessionTaskStorage(){try{return typeof sessionStorage==='undefined'?null:sessionStorage;}catch{return null;}}
function restoreSessionTaskIds(){
  if(typeof window==='undefined')return;
  let restored=0;
  let datasetRestored=false;
  const storage=sessionTaskStorage();
  if(!storage){note('session-resume-status','当前运行环境不支持标签页恢复；刷新后需手工查询作业 ID。',true);return;}
  try {
    const raw=storage.getItem(SESSION_TASK_IDS_KEY);
    const saved=raw?JSON.parse(raw):null;
    if((saved?.schema==='newera-session-task-identities-v1'||saved?.schema===SESSION_TASK_IDS_SCHEMA)
        &&saved.ids&&typeof saved.ids==='object'){
      for(const id of SESSION_TASK_ID_FIELDS){const value=saved.ids[id];
        if(typeof value==='string'&&/^[0-9a-f]{32}$/.test(value)&&$(id)){$(id).value=value;restored++;}}
      if(saved.schema===SESSION_TASK_IDS_SCHEMA&&validSessionDatasetId(saved.dataset_id)){$('dataset').value=saved.dataset_id;datasetRestored=true;}
      const binding=saved.schema===SESSION_TASK_IDS_SCHEMA?saved.snapshot_binding:null;
      if(binding&&typeof binding==='object'&&binding.run_id===$('scope-run')?.value
          &&/^[0-9a-f]{32}$/.test(binding.run_id)&&validSessionSnapshotId(binding.snapshot_id)){
        pendingSnapshotBinding={run_id:binding.run_id,snapshot_id:binding.snapshot_id};
      }
    }
  } catch {try{storage.removeItem(SESSION_TASK_IDS_KEY);}catch{}}
  if(restored||datasetRestored||pendingSnapshotBinding)note('session-resume-status',
    `${datasetRestored?'已恢复数据集身份与 ': '已恢复'}${restored} 个作业/收据 ID。${pendingSnapshotBinding?'快照身份已恢复，需重新核验后才能用于查询。':''}令牌、查询文本和结果正文不会保存；重新连接后请逐项查询状态并重核授权。`);
}
function verifyPendingSnapshotBinding(runId,snapshotId){
  if(!pendingSnapshotBinding)return {status:'not_recorded'};
  const matched=pendingSnapshotBinding.run_id===runId&&pendingSnapshotBinding.snapshot_id===snapshotId;
  pendingSnapshotBinding=null;
  return {status:matched?'matched':'changed'};
}
function saveSessionTaskIds(){
  const storage=sessionTaskStorage();
  if(!storage)return;
  const ids={};
  for(const id of SESSION_TASK_ID_FIELDS){const value=$(id)?.value.trim();if(value&&/^[0-9a-f]{32}$/.test(value))ids[id]=value;}
  try {
    const datasetId=$('dataset')?.value.trim();
    const active=state.snapshot;
    const activeBinding=active&&active.run_id===ids['scope-run']&&/^[0-9a-f]{32}$/.test(active.run_id)
      &&validSessionSnapshotId(active.snapshot_id)?{run_id:active.run_id,snapshot_id:active.snapshot_id}:null;
    const pendingBinding=pendingSnapshotBinding&&pendingSnapshotBinding.run_id===ids['scope-run']
      ?pendingSnapshotBinding:null;
    const snapshotBinding=activeBinding||pendingBinding;
    if(Object.keys(ids).length||validSessionDatasetId(datasetId))storage.setItem(SESSION_TASK_IDS_KEY,
      JSON.stringify({schema:SESSION_TASK_IDS_SCHEMA,ids,...(validSessionDatasetId(datasetId)?{dataset_id:datasetId}:{}),
        ...(snapshotBinding?{snapshot_binding:snapshotBinding}:{})}));
    else storage.removeItem(SESSION_TASK_IDS_KEY);
  } catch {note('session-resume-status','浏览器未提供会话存储；刷新后需手工输入作业 ID。',true);}
}
if(typeof window!=='undefined'){
  restoreSessionTaskIds();
  for(const id of SESSION_TASK_ID_FIELDS){$(id)?.addEventListener('input',saveSessionTaskIds);$(id)?.addEventListener('change',saveSessionTaskIds);}
  $('dataset')?.addEventListener('input',saveSessionTaskIds);
  $('dataset')?.addEventListener('change',saveSessionTaskIds);
  if(typeof window.addEventListener==='function')window.addEventListener('beforeunload',saveSessionTaskIds);
}
const discovery = {dataset:null, mode:null, family:null, language:null, cursor:null, page:0, selected:new Set()};
const coverage = {dataset:null, cursor:null, page:0};
const coverageJobs = {cursor:null, page:0};
let guidedCoverage = null;
const coverageCandidates = {cursor:null, seen:new Set()};
const importSources = {dataset:null, cursor:null, manifest:null, page:0};
const history = {cursor:null, page:0};
const preflightHistory = {cursor:null, page:0};
const publicationHistory = {cursor:null, page:0};
let busy = false;
let authorizationEpoch = 0;
let viewEpoch = 0;
function viewTicket(){return {authorization:authorizationEpoch,view:viewEpoch};}
function checkView(ticket){if(ticket.authorization!==authorizationEpoch||ticket.view!==viewEpoch)throw new Error('访问状态已变化或查询结果已变化，请重新请求。');}
async function applyToCurrentView(path,body,apply){const ticket=viewTicket(),result=await api(path,body);checkView(ticket);return apply(result);}
const hex = () => Array.from(crypto.getRandomValues(new Uint8Array(16)), x => x.toString(16).padStart(2,'0')).join('');
function note(id, text, warning=false) { const el=$(id); el.textContent=text; el.classList.toggle('warn',warning); }
function show(id, object) { $(id).textContent=JSON.stringify(object,null,2); $(id).classList.remove('hidden'); }
function ref() { if(!state.ref) throw new Error('请先查询或恢复已发布结果。'); return state.ref; }
function selectedCodeGraphName(){const name=$('code-graph-name').value.trim()||'epsilongraph_code.sqlite';
  if(!/^(?:epsilongraph_code|candidate-code-graph-[A-Za-z0-9_-]{1,80})\.sqlite$/.test(name))
    throw new Error('请输入有效的本地代码图文件名。');
  return name;}
let batchPlanAfter=null,batchPlanCatalogVersion=0;
function clearBatchPlanCatalog(){batchPlanAfter=null;batchPlanCatalogVersion++;$('index-batch-plan-catalog').replaceChildren();$('index-batch-plan-next').disabled=true;}
function clearAuthorizationState(){
  clearLocalUpload();
  $('upload-collection').replaceChildren();
  drawExtractionCapabilities({});
  state.baseline=null;
  $('compare-baseline-status').textContent='';
  $('batch-output').replaceChildren();
  $('cpu-preview-results').replaceChildren();
  $('benchmark-results').replaceChildren();
  $('cpu-lab-results').replaceChildren();
  $('research-results').replaceChildren();
  $('pack-verification').textContent='';
  $('pack-file').value='';
  $('research-file').value='';
  $('research-verdict').textContent='';
  $('benchmark-files').value='';

  authorizationEpoch++;
  const ids=SESSION_TASK_ID_FIELDS.map(id=>$(id)?.value||'');
  const active=state.snapshot;
  if(active&&active.run_id===$('scope-run')?.value&&validSessionSnapshotId(active.snapshot_id))
    pendingSnapshotBinding={run_id:active.run_id,snapshot_id:active.snapshot_id};
  resetFor(null);clearDiscovery();clearCoverage();clearCoverageJobs();clearGuidedCoverage();clearImportSources();
  clearHistory();clearPreflightHistory();clearPublicationHistory();clearBatchPlanCatalog();
  ['coverage-id-after','coverage-id-through','coverage-boundaries','coverage-shard-ids'].forEach(id=>$(id).value='');
  $('ready-results').replaceChildren();$('index-batch-plan').replaceChildren();$('index-preflight-output').textContent='';
  $('index-preflight-output').classList.add('hidden');$('index-preflight-summary').textContent='';
  $('index-publication-output').textContent='';$('index-publication-output').classList.add('hidden');
  $('index-publication-summary').textContent='';state.snapshot=null;
  note('scope-active','当前查询：启动时指定的快照。');
  SESSION_TASK_ID_FIELDS.forEach((id,i)=>{if($(id))$(id).value=ids[i];});
  saveSessionTaskIds();
}
async function api(path, body) {
  const token=$('token').value.trim();
  const epoch=authorizationEpoch;
  if(!/^[0-9a-f]{64}$/.test(token)) throw new Error('请输入本机的 64 位访问令牌。');
  const options={method:body===undefined?'GET':'POST',headers:{'Authorization':'Bearer '+token},cache:'no-store'};
  if(body!==undefined){options.headers['Content-Type']='application/json';options.body=JSON.stringify(body);}
  const response=await fetch(path,options); let data;
  if(response.status===403&&epoch===authorizationEpoch)clearAuthorizationState();
  try {data=await response.json();} catch {throw new Error('服务返回了无法解析的响应。');}
  if(response.status!==403&&(epoch!==authorizationEpoch||$('token').value.trim()!==token))throw new Error('访问状态已变化，请重新请求。');
  if(!response.ok) {
    if(path==='/v1/scope/coverage/run'&&response.status===409){if(typeof data.admission?.check_id==='string'&&/^[0-9a-f]{32}$/.test(data.admission.check_id))$('coverage-job-id').value=data.admission.check_id;throw new Error('已有未结束或未确认的覆盖作业，请查询作业状态。');}
    if(path==='/v1/index/publication'&&response.status===409&&data.error==='catalog_index_publication_busy')
      throw new Error('共享目录已有索引出版作业；当前作业未启动，可按作业 ID 查询。');
    if(path==='/v1/index/publication'&&response.status===409&&typeof data.admission?.check_id==='string'&&/^[0-9a-f]{32}$/.test(data.admission.check_id)){
      $('index-publication-id').value=data.admission.check_id;
      throw new Error('已有未结束或未确认的索引出版，已填入作业 ID；请查询状态。');
    }
    if(path==='/v1/index/preflight'&&response.status===409&&typeof data.admission?.check_id==='string'&&/^[0-9a-f]{32}$/.test(data.admission.check_id)){
      $('index-preflight-id').value=data.admission.check_id;
      throw new Error('已有未结束或未确认的预检查，已填入其作业 ID；请查询状态。');
    }
    if(path==='/v1/query/resume'&&response.status===409&&data.error==='queued_contract_changed')
      throw new Error('原作业的执行环境、GPU 或预算已变化，不能安全继续；请重新提交查询。');
    if(path==='/v1/snapshots/check'&&response.status===409&&typeof data.admission?.check_id==='string'&&/^[0-9a-f]{32}$/.test(data.admission.check_id)){
      $('scope-check-id').value=data.admission.check_id;
      throw new Error('已有未结束或未确认的检查，已填入其检查 ID；请查询状态后重试。');
    }
    if(path==='/v1/import/preview'&&response.status===409&&typeof data.admission?.check_id==='string'&&/^[0-9a-f]{32}$/.test(data.admission.check_id)){
      $('import-preview-id').value=data.admission.check_id;
      throw new Error('已有未结束或未确认的预览，已填入其作业 ID；请查询状态。');
    }
    if(['/v1/import/commit','/v1/import/replay'].includes(path)&&response.status===409&&typeof data.admission?.check_id==='string'&&/^[0-9a-f]{32}$/.test(data.admission.check_id)){
      $('import-commit-id').value=data.admission.check_id;
      throw new Error('已有未结束或未确认的导入，已填入其作业 ID；请查询状态。');
    }
    if(['/v1/import/commit','/v1/import/replay'].includes(path)&&response.status===409&&data.error==='import_preview_already_reserved'
        &&typeof data.commit_id==='string'&&/^[0-9a-f]{32}$/.test(data.commit_id)){
      $('import-commit-id').value=data.commit_id;
      throw new Error('该操作已有后续导入作业，已填入作业 ID；请查看状态。');
    }
    if(path==='/v1/query/benchmark'&&data.error==='ir_measures_not_installed')
      throw new Error('请安装 newera-rag[evaluation] 后重启，或取消外部交叉校验。');
    if(data.error==='pyversity_not_installed')
      throw new Error('请安装 newera-rag[diversity] 后重启，或将多样性强度设为 0。');
    if(data.error==='bm25s_not_installed')
      throw new Error('请安装 newera-rag[bm25s] 后重启，或取消 BM25S。');
    if(path==='/v1/query/preview'&&data.error==='rapidfuzz_not_installed')
      throw new Error('服务未安装 RapidFuzz。请安装 newera-rag[fuzzy] 后重启，或取消容错匹配。');
    if(path==='/v1/query/preview'&&data.error==='tantivy_not_installed')
      throw new Error('服务未安装 Tantivy。请安装 newera-rag[tantivy] 后重启，或取消补充召回。');
    const error=new Error(path.startsWith('/v1/local-upload/')&&data.detail?data.detail:'请求未完成：'+String(data.error||response.status));error.status=response.status;error.code=data.error;throw error;
  }
  return data;
}
async function action(button, fn) {
  const status=button.closest('#local-docs')?'upload-status':
    button.closest('#evidence-search, #evidence-verify')?'evidence-status':'message';
  if(busy) {note(status,'已有操作进行中，请等待完成。',true);return;}
  if(status==='evidence-status')note(status,'');
  busy=true;
  button.disabled=true;
  try {await fn();} catch(error) {note(status,error.message||'操作失败，请检查服务状态。',true);}
  finally {button.disabled=button.id==='upload-apply'?!localUpload?.approval:button.id==='scope-next'?!discovery.cursor:button.id==='coverage-next'?!coverage.cursor:button.id==='coverage-jobs-next'?!coverageJobs.cursor:button.id==='coverage-candidate-next'?!coverageCandidates.cursor||coverageCandidates.seen.size>=256:button.id==='history-next'?!history.cursor:button.id==='index-preflight-next'?!preflightHistory.cursor:button.id==='index-publication-next'?!publicationHistory.cursor:button.id==='import-source-next'?importSources.cursor===null:false;busy=false;}
}
function button(text, fn) {const b=document.createElement('button');b.className='secondary';b.textContent=text;b.addEventListener('click',()=>action(b,fn));return b;}
function drawReadiness(data){
  const box=$('ready-results');box.replaceChildren();
  const valid=item=>item&&['ready','busy','recovery_required'].includes(item.status);
  if(data?.schema!=='newera-local-admission-observation-v1'||!valid(data.query)||!valid(data.snapshot_checks)||!valid(data.import_previews)||!valid(data.import_commits)||!valid(data.index_preflights)||!valid(data.index_publications)
      ||data.gpu!=='not_checked'||data.snapshot_scope!=='not_checked'||data.validity!=='point_in_time_not_reserved')
    throw new Error('准入观察格式无效。');
  const label={ready:'观察时可准入',busy:'当前忙碌',recovery_required:'需要恢复核查'};
  for(const [title,item,idKey,kind] of [['查询作业',data.query,'run_id','query'],['快照检查',data.snapshot_checks,'check_id','snapshot'],['导入预览',data.import_previews,'check_id','preview'],['导入提交',data.import_commits,'check_id','commit'],['索引预检查',data.index_preflights,'check_id','index'],['索引出版',data.index_publications,'check_id','publication']]){
    const row=document.createElement('div');row.className='history-item';
    const status=document.createElement('span');status.textContent=title+'：'+label[item.status];row.append(status);
    const id=item[idKey];
    if(typeof id==='string'&&/^[0-9a-f]{32}$/.test(id))row.append(button('查看阻塞作业',async()=>{
      if(kind==='query'){$('query-id').value=id;show('inspect-output',await api('/v1/query/status/'+id));}
      else if(kind==='snapshot'){$('scope-check-id').value=id;show('scope-output',await api('/v1/snapshots/check-status/'+id));}
      else if(kind==='preview'){$('import-preview-id').value=id;drawImportPreview(await api('/v1/import/preview/'+id));}
      else if(kind==='index'){$('index-preflight-id').value=id;drawIndexPreflight(await api('/v1/index/preflight/'+id));}
      else if(kind==='publication'){$('index-publication-id').value=id;drawIndexPublication(await api('/v1/index/publication/'+id));}
      else{$('import-commit-id').value=id;drawImportCommit(await api('/v1/import/commit/'+id));}
      note('message','已读取作业状态；未知结果不会自动重跑。');
    }));
    box.append(row);
  }
  const limit=document.createElement('p');limit.className='muted subtle';limit.textContent='仅为当前观察，未保留准入；快照授权和 GPU 尚未检查，查询时会重新核验。';box.append(limit);
}
function drawIndexPreflight(data){
  if(!data||typeof data.state!=='string'||typeof data.check_id!=='string'||!/^[0-9a-f]{32}$/.test(data.check_id))throw new Error('预检查状态格式无效。');
  if(data.state==='succeeded'){
    const report=data.report,rows=report?.records;
    if(report?.schema!=='newera-index-build-preflight-v1'||!Array.isArray(rows)||rows.length<1||rows.length>16
      ||!Number.isInteger(report.max_chunks_total)||!Number.isInteger(report.max_chunks_per_record)
      ||rows.some(row=>!row||typeof row.status!=='string'||(row.chunk_count!==undefined&&(!Number.isInteger(row.chunk_count)||row.chunk_count<0))))
      throw new Error('预检查结果格式无效。');
    const chunks=rows.reduce((sum,row)=>sum+(row.chunk_count||0),0);
    const ready=rows.every(row=>row.status==='ready_for_build'&&row.chunk_count>0&&row.chunk_count<=report.max_chunks_per_record)&&chunks<=report.max_chunks_total;
    note('index-preflight-summary',`分块预算${ready?'通过':'未通过'}：${rows.length} 条记录、${chunks}/${report.max_chunks_total} 块。仅为检查时状态，不代表可发布或可训练。`,!ready);
    note('message','预检查已完成；结果仅反映检查时的分块预算。');
  }else {const action=jobActionNotice(data);note('index-preflight-summary',action||'预检查尚未确认；请按作业 ID 查询状态。',true);note('message',action||'预检查尚未确认；请查询作业状态。',true);}
  show('index-preflight-output',data);
}
function drawIndexPublication(data){
  if(!data||typeof data.run_id!=='string'||!/^[0-9a-f]{32}$/.test(data.run_id))throw new Error('索引出版状态格式无效。');
  show('index-publication-output',data);
  if(data.receipt_observation==='job_binding_matched')note('index-publication-summary','已观察到与作业绑定的提交收据；训练资格未评估。');
  else if(data.job_state==='failed'&&data.failure_observation?.status==='busy_not_started'&&data.failure_observation.evidence==='receipted_worker_report')
    note('index-publication-summary','工作进程报告目录数据库被其他写入作业占用，出版未开始；锁的当前状态未检查，请核对状态后重新操作。',true);
  else if(jobActionNotice(data))note('index-publication-summary',jobActionNotice(data),true);
  else note('index-publication-summary','尚未确认该作业的提交收据；请检查作业状态，勿自动重试。',true);
}
function clearPublicationHistory(){publicationHistory.cursor=null;publicationHistory.page=0;$('index-publication-history').replaceChildren();$('index-publication-history-status').textContent='';$('index-publication-next').disabled=true;}
async function loadPublicationHistory(next){
  if(next&&!publicationHistory.cursor)throw new Error('没有下一页。');
  const cursor=next?publicationHistory.cursor:null;if(!next)clearPublicationHistory();
  const data=await api('/v1/index/publication/jobs',{limit:16,...(cursor?{before:cursor}:{})});
  if(!Array.isArray(data.jobs)||data.jobs.length>16||!(data.next_cursor===null||/^[0-9a-f]{32}$/.test(data.next_cursor))||data.authorization!=='not_rechecked')
    {clearPublicationHistory();throw new Error('出版作业列表格式无效。');}
  const box=$('index-publication-history');box.replaceChildren();
  for(const job of data.jobs){
    if(!job||typeof job.run_id!=='string'||!/^[0-9a-f]{32}$/.test(job.run_id)||typeof job.state!=='string'||!Number.isFinite(job.created_at)||Math.abs(job.created_at)>8640000000000)
      {clearPublicationHistory();throw new Error('出版作业记录格式无效。');}
    const row=document.createElement('div');row.className='history-item';
    const label=document.createElement('span');label.textContent=new Date(job.created_at*1000).toLocaleString()+' · '+job.state+' · '+job.run_id;row.append(label);
    row.append(button('查询出版状态',async()=>{$('index-publication-id').value=job.run_id;drawIndexPublication(await api('/v1/index/publication/'+job.run_id));}));box.append(row);
  }
  publicationHistory.cursor=data.next_cursor;publicationHistory.page=next?publicationHistory.page+1:1;
  $('index-publication-next').disabled=!publicationHistory.cursor;
  note('index-publication-history-status',`第 ${publicationHistory.page} 页；注册未观察到并不代表可以重试，状态和授权需重新检查。`);
}
function clearPreflightHistory(){preflightHistory.cursor=null;preflightHistory.page=0;$('index-preflight-history').replaceChildren();$('index-preflight-history-status').textContent='';$('index-preflight-next').disabled=true;}
async function loadPreflightHistory(next){
  if(next&&!preflightHistory.cursor)throw new Error('没有下一页。');
  const cursor=next?preflightHistory.cursor:null;if(!next)clearPreflightHistory();
  const data=await api('/v1/index/preflight/jobs',{limit:16,...(cursor?{before:cursor}:{})});
  if(!Array.isArray(data.jobs)||data.jobs.length>16||!(data.next_cursor===null||/^[0-9a-f]{32}$/.test(data.next_cursor))||data.authorization!=='not_rechecked')
    {clearPreflightHistory();throw new Error('预检查作业列表格式无效。');}
  const box=$('index-preflight-history');box.replaceChildren();
  for(const job of data.jobs){
    if(!job||typeof job.check_id!=='string'||!/^[0-9a-f]{32}$/.test(job.check_id)||typeof job.state!=='string'||!Number.isFinite(job.created_at)||Math.abs(job.created_at)>8640000000000)
      {clearPreflightHistory();throw new Error('预检查作业记录格式无效。');}
    const row=document.createElement('div');row.className='history-item';
    const label=document.createElement('span');label.textContent=new Date(job.created_at*1000).toLocaleString()+' · '+job.state+' · '+job.check_id;row.append(label);
    row.append(button('查询预检查',async()=>{$('index-preflight-id').value=job.check_id;drawIndexPreflight(await api('/v1/index/preflight/'+job.check_id));}));box.append(row);
  }
  preflightHistory.cursor=data.next_cursor;preflightHistory.page=next?preflightHistory.page+1:1;
  $('index-preflight-next').disabled=!preflightHistory.cursor;
  note('index-preflight-history-status',`第 ${preflightHistory.page} 页；作业状态为历史记录，查询结果时重新核验授权。`);
}
function clearDiscovery() {
  $('research-results').replaceChildren();
  $('research-verdict').textContent='';
  discovery.dataset=null;discovery.mode=null;discovery.family=null;discovery.language=null;discovery.cursor=null;discovery.page=0;discovery.selected.clear();
  $('scope-results').replaceChildren();$('scope-status').textContent='';$('scope-next').disabled=true;
  note('evidence-scope','接入资料后可直接检索本批，也可以从来源范围选择记录。');
  note('evidence-status','');
  $('scope-output').textContent='';$('scope-output').classList.add('hidden');
  $('index-preflight-output').textContent='';$('index-preflight-output').classList.add('hidden');$('index-preflight-summary').textContent='';
  note('scope-selection','已选择 0 条记录。');
}
function clearCoverage(){coverage.dataset=null;coverage.cursor=null;coverage.page=0;$('coverage-results').replaceChildren();$('coverage-status').textContent='';$('coverage-next').disabled=true;}
async function loadCoverage(next){
  const dataset=$('dataset').value.trim();if(!dataset)throw new Error('请输入数据集 ID。');
  if(next&&(!coverage.cursor||coverage.dataset!==dataset))throw new Error('覆盖范围已更改，请重新查看。');
  const cursor=next?coverage.cursor:null;if(!next)clearCoverage();
  const data=await api('/v1/scope/coverage',{dataset_id:dataset,limit:100,...(cursor?{cursor}:{})});
  if($('dataset').value.trim()!==dataset){clearCoverage();throw new Error('数据集已更改，请重新查看。');}
  if(data?.schema!=='newera-audit-source-coverage-page-v1'||data.dataset_id!==dataset||data.scope!=='authorized_records_in_this_page_only'
      ||!Array.isArray(data.groups)||data.groups.length>100||!Number.isInteger(data.authorized_records)||data.authorized_records<0||data.authorized_records>100
      ||!(data.next_cursor===null||typeof data.next_cursor==='string')||data.last_page!==(data.next_cursor===null)
      ||data.groups.some(g=>!g||![g.source_family,g.language].every(x=>x===null||typeof x==='string')
        ||![g.records,g.active_pair_model_unchecked,g.missing_or_stale_pair].every(n=>Number.isInteger(n)&&n>=0)
        ||g.records!==g.active_pair_model_unchecked+g.missing_or_stale_pair)
      ||data.groups.reduce((sum,g)=>sum+g.records,0)!==data.authorized_records){clearCoverage();throw new Error('来源覆盖结果格式无效。');}
  const box=$('coverage-results');box.replaceChildren();
  for(const group of data.groups){const row=document.createElement('div');row.className='history-item';
    const label=document.createElement('span');label.textContent=(group.source_family||'来源未标注')+' · '+(group.language||'语言未标注')+'：'+group.records+' 条，活动索引对 '+group.active_pair_model_unchecked+'，缺失或过期 '+group.missing_or_stale_pair;row.append(label);
    if(group.source_family&&group.language)row.append(button('按此筛选',async()=>{$('scope-family').value=group.source_family;$('scope-language').value=group.language;clearDiscovery();await discoverPage(false);}));box.append(row);}
  coverage.dataset=dataset;coverage.cursor=data.next_cursor;coverage.page=next?coverage.page+1:1;$('coverage-next').disabled=!coverage.cursor;
  note('coverage-status',`第 ${coverage.page} 页：${data.authorized_records} 条当前授权记录；仅统计本页。索引模型兼容性和训练资格未评估。`);
}
function clearCoverageJobs(){coverageJobs.cursor=null;coverageJobs.page=0;$('coverage-jobs-results').replaceChildren();$('coverage-jobs-status').textContent='';$('coverage-job-status').textContent='';$('coverage-jobs-next').disabled=true;$('coverage-job-output').textContent='';$('coverage-job-output').classList.add('hidden');}
function clearGuidedCoverage(){guidedCoverage=null;coverageCandidates.cursor=null;coverageCandidates.seen.clear();$('coverage-guided-status').textContent='';$('coverage-candidate-status').textContent='';$('coverage-candidate-results').replaceChildren();$('coverage-candidate-next').disabled=true;}
async function restoreGuidedPrefix(plan,ids,raw,token){
  const result=await api('/v1/scope/coverage/restore',{plan_run_id:plan.planRunId,shard_run_ids:ids});
  if(guidedCoverage!==plan||$('token').value.trim()!==token||$('dataset').value.trim()!==plan.dataset||$('coverage-boundaries').value!==plan.boundaries.join('\n')||$('coverage-shard-ids').value!==raw)throw new Error('访问状态已变化，请重新验证分片。');
  if(result.plan_run_id!==plan.planRunId||result.dataset_id!==plan.dataset||result.plan_authorization!=='rechecked'||result.shard_authorization!=='historical_not_rechecked'||result.completed_shards!==ids.length||result.total_shards!==plan.boundaries.length+1||JSON.stringify(result.shard_run_ids)!==JSON.stringify(ids))throw new Error('分片恢复结果格式无效。');
  plan.jobs=[...ids];plan.next=ids.length;plan.pending=null;$('coverage-shard-ids').value=ids.join('\n');note('coverage-guided-status',`已验证 ${ids.length}/${result.total_shards} 个历史分片；合并时重新授权和复核。`);
}
async function loadCoverageCandidates(next){
  const plan=guidedCoverage,token=$('token').value.trim();
  if(!plan||plan.dataset!==$('dataset').value.trim()||$('coverage-boundaries').value!==plan.boundaries.join('\n'))throw new Error('请先重查并读取分片计划。');
  if(next&&(!coverageCandidates.cursor||coverageCandidates.seen.size>=256))throw new Error('没有可继续显示的候选页。');
  const before=next?coverageCandidates.cursor:null;
  if(!next){coverageCandidates.cursor=null;coverageCandidates.seen.clear();$('coverage-candidate-results').replaceChildren();}
  const result=await api('/v1/scope/coverage/candidates',{plan_run_id:plan.planRunId,before,limit:16});
  if(guidedCoverage!==plan||$('token').value.trim()!==token||$('dataset').value.trim()!==plan.dataset||$('coverage-boundaries').value!==plan.boundaries.join('\n'))throw new Error('访问状态已变化，请重新查找候选。');
  if(result.plan_run_id!==plan.planRunId||result.dataset_id!==plan.dataset||result.plan_authorization!=='rechecked'||result.shard_authorization!=='historical_not_rechecked'||result.total_shards!==plan.boundaries.length+1||!Array.isArray(result.candidates)||result.candidates.length>16||!(result.next_cursor===null||/^[0-9a-f]{32}$/.test(result.next_cursor))||(next&&result.next_cursor===before)||!Number.isInteger(result.examined_jobs)||result.examined_jobs<0||result.examined_jobs>16||result.candidates.length>result.examined_jobs||!Number.isInteger(result.unverifiable_jobs)||result.unverifiable_jobs<0||result.unverifiable_jobs>result.examined_jobs)throw new Error('分片候选格式无效。');
  for(const candidate of result.candidates){if(!candidate||!Number.isInteger(candidate.shard_index)||candidate.shard_index<0||candidate.shard_index>=result.total_shards||typeof candidate.run_id!=='string'||!/^[0-9a-f]{32}$/.test(candidate.run_id))throw new Error('分片候选格式无效。');}
  const box=$('coverage-candidate-results');for(const candidate of result.candidates){if(coverageCandidates.seen.has(candidate.run_id)||coverageCandidates.seen.size>=256)continue;coverageCandidates.seen.add(candidate.run_id);const row=document.createElement('div');row.className='history-item';const label=document.createElement('span');label.textContent=`范围 ${candidate.shard_index+1}/${result.total_shards} · ${candidate.run_id}（历史收据）`;row.append(label);
    row.append(button('选择并验证',async()=>{if(guidedCoverage!==plan||candidate.shard_index!==plan.jobs.length||$('coverage-shard-ids').value!==plan.jobs.join('\n'))throw new Error('请按计划范围顺序选择，并先验证已有前缀。');await restoreGuidedPrefix(plan,[...plan.jobs,candidate.run_id],$('coverage-shard-ids').value,$('token').value.trim());}));box.append(row);}
  coverageCandidates.cursor=result.next_cursor;$('coverage-candidate-next').disabled=!result.next_cursor||coverageCandidates.seen.size>=256;
  note('coverage-candidate-status',`本页检查 ${result.examined_jobs} 个近期作业，${result.unverifiable_jobs} 个无法核验；历史候选需逐个选择，可能有更多页。`);
}
async function scanNextPlannedShard(){
  const plan=guidedCoverage,token=$('token').value.trim();
  if(!plan||plan.dataset!==$('dataset').value.trim()||$('coverage-boundaries').value!==plan.boundaries.join('\n')||$('coverage-shard-ids').value!==plan.jobs.join('\n'))throw new Error('请先重查计划并验证已完成分片。');
  if(plan.pending)throw new Error('已有分片尚未确认完成，请按其作业 ID 查询或手动恢复。');
  if(plan.next>=plan.boundaries.length+1)throw new Error('计划分片均已完成。');
  const index=plan.next,id=hex(),lower=index===0?null:plan.boundaries[index-1],upper=index===plan.boundaries.length?null:plan.boundaries[index];
  plan.pending={id,index};$('coverage-job-id').value=id;$('coverage-id-after').value=lower||'';$('coverage-id-through').value=upper||'';
  note('coverage-guided-status',`正在扫描第 ${index+1}/${plan.boundaries.length+1} 个分片；作业 ID ${id}。`);
  let result;try{result=await runCoverageWithProgress({dataset_id:plan.dataset,run_id:id,id_after:lower,id_through:upper});}
  catch(error){if(guidedCoverage===plan)note('coverage-guided-status',`第 ${index+1} 个分片状态未确认，请查询作业 ${id}；不会自动重试。`,true);throw error;}
  if(guidedCoverage!==plan||$('token').value.trim()!==token||$('dataset').value.trim()!==plan.dataset||$('coverage-boundaries').value!==plan.boundaries.join('\n')||$('coverage-shard-ids').value!==plan.jobs.join('\n'))throw new Error('访问状态已变化，请重新查询作业。');
  drawCoverageJob(result);
  if(result.run_id!==id||result.state!=='succeeded'||result.coverage?.artifact_status!=='verified'||result.coverage.coverage_scope!=='shard'||result.coverage.dataset_id!==plan.dataset||result.coverage.coverage_status!=='complete'){
    note('coverage-guided-status',`第 ${index+1} 个分片尚未确认完成，请查询或手动恢复作业 ${id}；不会自动重试。`,true);return;
  }
  plan.jobs.push(id);plan.next++;plan.pending=null;$('coverage-shard-ids').value=plan.jobs.join('\n');
  if(plan.next===plan.boundaries.length+1){note('coverage-guided-status',`已完成 ${plan.next} 个分片并填入合并作业 ID；合并时将重新授权和复核。`);}
  else note('coverage-guided-status',`已完成 ${plan.next}/${plan.boundaries.length+1} 个分片，可继续下一个。`);
}
async function runCoverageWithProgress(body){
  let active=true,polling=false,denied=false;
  const initialToken=$('token').value.trim(),initialEpoch=authorizationEpoch;
  const timer=setInterval(async()=>{
    if(!active||denied||polling||$('coverage-job-id').value!==body.run_id)return;
    polling=true;
    try{const response=await fetch('/v1/scope/coverage/jobs/'+body.run_id,
        {method:'GET',headers:{'Authorization':'Bearer '+initialToken},cache:'no-store'});
      if(!active||authorizationEpoch!==initialEpoch||$('token').value.trim()!==initialToken||$('coverage-job-id').value!==body.run_id)return;
      if(response.status===403){denied=true;clearAuthorizationState();return;}
      if(!response.ok)return;
      const result=await response.json();
      if(active&&authorizationEpoch===initialEpoch&&$('token').value.trim()===initialToken&&$('coverage-job-id').value===body.run_id&&result.state==='running')drawCoverageJob(result);
    }catch(error){}finally{polling=false;}
  },1500);
  try{const result=await api('/v1/scope/coverage/run',body);
    if(denied||$('token').value.trim()!==initialToken||$('coverage-job-id').value!==body.run_id)
      throw new Error('访问状态已变化，请重新查询覆盖作业。');
    return result;
  }finally{active=false;clearInterval(timer);}
}
function drawCoverageJob(data){
  if(!data||typeof data.state!=='string'||typeof data.run_id!=='string'||!/^[0-9a-f]{32}$/.test(data.run_id)
      ||data.current_authorization!=='not_rechecked'||data.training_eligibility!=='not_evaluated')throw new Error('覆盖作业状态格式无效。');
  if(data.state==='succeeded'&&data.coverage_plan){
    const p=data.coverage_plan;if(p.artifact_status!=='verified'||p.coverage_plan_status!=='complete'||!Number.isInteger(p.shards)||!Number.isInteger(p.authorized_records)||typeof p.dataset_id!=='string'||p.current_authorization!=='not_rechecked')throw new Error('分片计划收据格式无效。');
    $('coverage-resume-id').value='';note('coverage-job-status',`数据集 ${p.dataset_id}：历史计划 ${p.shards} 个范围，${p.authorized_records} 条；使用边界前需重新授权。`);show('coverage-job-output',data);return;
  }
  if(data.state==='succeeded'){
    const result=data.coverage;
    if(result?.artifact_status!=='verified'||!['partial','complete'].includes(result.coverage_status)
        ||!(Number.isInteger(result.pages)||(result.coverage_scope==='merged'&&result.pages===null))||!Number.isInteger(result.authorized_records)
        ||!Number.isInteger(result.active_pairs)||!Number.isInteger(result.missing_or_stale_pairs)
        ||result.active_pairs+result.missing_or_stale_pairs!==result.authorized_records
        ||typeof result.dataset_id!=='string'||result.current_authorization!=='not_rechecked')throw new Error('覆盖收据格式无效。');
    const limitReached=result.coverage_status==='partial'&&result.reason==='total_page_limit'&&result.pages>=1024;
    const isShard=result.coverage_scope==='shard';
    $('coverage-resume-id').value=result.coverage_status==='partial'&&!limitReached&&!isShard?data.run_id:'';
    note('coverage-job-status',`数据集 ${result.dataset_id}${isShard?'（单个分片）':result.coverage_scope==='merged'?'（分片合并）':''}：${result.coverage_status==='complete'?'扫描与复核完成':'部分完成'}，${result.pages===null?'页数未记录':result.pages+' 页'}、${result.authorized_records} 条；活动索引对 ${result.active_pairs}，缺失或过期 ${result.missing_or_stale_pairs}。${limitReached?'已达账本页数上限，需要分片支持。':isShard&&result.coverage_status==='partial'?'分片续扫需填写原范围和作业 ID。':''}历史结果，当前授权未重查。`);
  }else if(data.state==='running'){
    const p=data.progress;note('coverage-job-status','作业运行中'+(p?(p.phase==='shard_replay'?`：复核分片 ${p.shard}/${p.shards}`:`：${p.phase} 第 ${p.pages} 页`):'；尚无进度事件')+'。');
  }else note('coverage-job-status',jobActionNotice(data)||'作业尚未确认完成；请查看状态，不会自动重跑。',true);
  show('coverage-job-output',data);
}
async function loadCoverageJobs(next){
  if(next&&!coverageJobs.cursor)throw new Error('没有下一页。');const cursor=next?coverageJobs.cursor:null;if(!next)clearCoverageJobs();
  const data=await api('/v1/scope/coverage/jobs',{limit:16,...(cursor?{before:cursor}:{})});
  if(!Array.isArray(data.jobs)||data.jobs.length>16||!(data.next_cursor===null||typeof data.next_cursor==='string')){clearCoverageJobs();throw new Error('覆盖作业列表格式无效。');}
  const box=$('coverage-jobs-results');box.replaceChildren();
  for(const job of data.jobs){if(!job||typeof job.check_id!=='string'||!/^[0-9a-f]{32}$/.test(job.check_id)||typeof job.state!=='string'||!Number.isFinite(job.created_at))throw new Error('覆盖作业条目无效。');
    const row=document.createElement('div');row.className='history-item';const label=document.createElement('span');label.textContent=new Date(job.created_at*1000).toLocaleString()+' · '+job.state+' · '+job.check_id;row.append(label);
    row.append(button('查看覆盖作业',async()=>{$('coverage-job-id').value=job.check_id;drawCoverageJob(await api('/v1/scope/coverage/jobs/'+job.check_id));}));box.append(row);}
  coverageJobs.cursor=data.next_cursor;coverageJobs.page=next?coverageJobs.page+1:1;$('coverage-jobs-next').disabled=!coverageJobs.cursor;
  note('coverage-jobs-status',`第 ${coverageJobs.page} 页；作业历史不代表当前授权。`);
}
function clearImportSources(){
  importSources.dataset=null;importSources.cursor=null;importSources.manifest=null;importSources.page=0;
  state.importPreview=null;
  $('import-source-results').replaceChildren();$('import-source-status').textContent='';$('import-source-next').disabled=true;
  $('import-preview-output').textContent='';$('import-preview-output').classList.add('hidden');
  $('import-commit-output').textContent='';$('import-commit-output').classList.add('hidden');
}
function drawImportPreview(result){
  state.importPreview=null;
  if(result?.state==='succeeded'){
    const preview=result.preview;
    if(preview?.schema!=='newera-audit-import-preview-v1'||preview.status!=='validated'
        ||preview.committed!==false||preview.training_eligibility!=='not_evaluated'
        ||result.source_freshness!=='not_rechecked')throw new Error('预览结果格式无效。');
    state.importPreview={id:result.preview_id,sourceRef:preview.source_ref||null};
    show('import-preview-output',{state:result.state,preview_id:result.preview_id,dataset_id:preview.dataset_id,
      record_count:preview.record_count,chunk_count:preview.chunk_count,source_sha256:preview.source_sha256,
      manifest_sha256:preview.manifest_sha256,source_freshness:result.source_freshness,
      committed:preview.committed,training_eligibility:preview.training_eligibility});
    note('message','预览已完成，记录尚未导入；来源当前状态需在提交前重新核验。');
  }else{show('import-preview-output',result);note('message',jobActionNotice(result)||'预览尚未确认，请按作业 ID 核查状态。',true);}
}
function drawImportCommit(result){
  if(!result||typeof result.state!=='string'||typeof result.commit_id!=='string')throw new Error('导入结果格式无效。');
  if(typeof result.replay_of==='string'&&/^[0-9a-f]{32}$/.test(result.replay_of))$('import-replay-source').value=result.replay_of;
  show('import-commit-output',result);
  if(result.state==='succeeded'&&result.import?.status==='committed')
    note('message','记录已导入审查目录；训练资格尚未评估，查询前需构建索引与新快照。');
  else if(result.state==='failed'&&result.failure_observation?.status==='busy_not_started'&&result.failure_observation.evidence==='receipted_worker_report')
    note('message','工作进程报告数据库被其他目录写入作业占用，未开始写入；锁的当前状态未检查。确认作业结束后可按重放流程继续。',true);
  else if(result.state==='not_started')note('message',result.replay_of?'重放尚未启动；可使用“继续未启动重放”。':'导入尚未启动；可使用“继续未启动导入”。',true);
  else note('message',jobActionNotice(result)||'导入尚未确认；请核对作业状态与记录进度，未知任务不会自动重跑。',true);
}
async function inspectImportSources(next){
  const dataset=$('dataset').value.trim();if(!dataset)throw new Error('请输入数据集 ID。');
  if(next&&(!Number.isInteger(importSources.cursor)||dataset!==importSources.dataset||!importSources.manifest))
    throw new Error('来源范围已更改，请重新检查。');
  const cursor=next?importSources.cursor:0, expected=next?importSources.manifest:null;
  if(!next)clearImportSources();
  const data=await api('/v1/import/sources',{dataset_id:dataset,limit:16,cursor,...(expected?{expected_manifest_sha256:expected}:{})});
  if($('dataset').value.trim()!==dataset){clearImportSources();throw new Error('数据集已更改，请重新检查。');}
  if(data?.schema!=='newera-audit-import-source-declarations-v1'||data.dataset_id!==dataset
      ||!['manifest_unbound','manifest_bound'].includes(data.status)||!Array.isArray(data.sources)||data.sources.length>16
      ||!(data.next_cursor===null||(Number.isInteger(data.next_cursor)&&data.next_cursor>cursor&&data.next_cursor<=1000))
      ||!(data.manifest_sha256===null||/^[0-9a-f]{64}$/.test(data.manifest_sha256))
      ||(expected&&data.manifest_sha256!==expected)||data.source_content!=='not_checked'||data.preview!=='not_performed')
    {clearImportSources();throw new Error('来源声明格式无效。');}
  const list=document.createElement('ul');
  for(const source of data.sources){
    if(!source||typeof source.source_path!=='string'||typeof source.sha256!=='string'||!/^[0-9a-f]{64}$/.test(source.sha256)
        ||typeof source.source_ref!=='string'||!/^[0-9a-f]{64}$/.test(source.source_ref))
      {clearImportSources();throw new Error('来源声明格式无效。');}
    const item=document.createElement('li'),text=document.createElement('span');text.textContent=source.source_path+' · SHA-256 '+source.sha256;item.append(text);
    item.append(button('预览此来源',async()=>{
      if($('dataset').value.trim()!==dataset||!data.manifest_sha256)throw new Error('数据集或清单已更改，请重新检查。');
      const id=hex();$('import-preview-id').value=id;note('message','正在验证来源；预览作业 ID 已保存。');
      drawImportPreview(await api('/v1/import/preview',{preview_id:id,dataset_id:dataset,source_ref:source.source_ref,manifest_sha256:data.manifest_sha256}));
    }));list.append(item);
  }
  $('import-source-results').replaceChildren(list);importSources.dataset=dataset;importSources.cursor=data.next_cursor;
  importSources.manifest=data.manifest_sha256;importSources.page=next?importSources.page+1:1;
  $('import-source-next').disabled=data.next_cursor===null;
  note('import-source-status',data.status==='manifest_unbound'?'当前审查授权未绑定来源清单，不能预览导入。':
    `第 ${importSources.page} 页，共声明 ${data.source_count} 个训练来源；正文和预览尚未检查。`);
}
let localUpload=null,localUploadVersion=0;
function clearLocalUpload(){
  localUpload=null;
  localUploadVersion++;
  $('upload-apply').disabled=true;
  $('upload-open').hidden=true;
  $('upload-receipt').hidden=true;
  $('upload-plan').replaceChildren();
  note('upload-status','');
}
function drawExtractionCapabilities(capabilities){
  $('upload-ocr').replaceChildren();
  for(const language of capabilities.ocr_languages||[]){
    const item=document.createElement('label'), check=document.createElement('input');
    check.type='checkbox';check.value=language;check.addEventListener('change',clearLocalUpload);
    item.append(check,document.createTextNode(' '+language));$('upload-ocr').append(item);
  }
  $('upload-tables').checked=Boolean(capabilities.pdf_tables);
  $('upload-tables').disabled=!capabilities.pdf_tables;
  $('upload-scan-tables').disabled=!capabilities.scan_tables;
  $('upload-scan-tables').checked=Boolean(capabilities.scan_tables);
  $('upload-advanced-tables').disabled=!capabilities.scan_tables;
  $('upload-advanced-tables').checked=false;
  note('upload-extract-state',!capabilities.pdf_text?'可安装 PDF 扩展启用页文本提取。':
    `PDF 文本已启用 · ${capabilities.pdf_tables?'表格已启用':'可安装 pdf-layout 启用表格'} · ${capabilities.ocr_languages?.length?'可选 OCR 语言':'OCR 需要 Poppler、Tesseract 和语言包'}`);
}
function sourceLabel(source){
  if(!source)return '';
  if(source.table){
    const kind=source.layout==='aligned'?'无边框表格候选':source.layout==='merged'?'合并格扫描表':
      source.method==='scan_grid'?'扫描表':'数字表';
    return `第 ${source.page} 页 · ${kind} ${source.table} · ${source.rows} 行 × ${source.columns} 列`+
      (source.deskew_degrees?` · 已校正 ${source.deskew_degrees}°，引用回指原页`:'');
  }
  if(source.method==='tesseract')return `第 ${source.page} 页 · OCR ${(source.languages||[]).join(' + ')}`+
    (Number.isFinite(source.mean_word_confidence)?` · 平均词置信度 ${source.mean_word_confidence}%`:'');
  return `第 ${source.page} 页 · PDF 文本层`;
}
function drawExtractionReview(row,item){
  const details=document.createElement('details'), label=document.createElement('summary'), pages=document.createElement('ul');
  const warnings={table_layout_limit:'表格版面超过限制',some_tables_omitted:'部分表格超出提取限制',
    no_text_layer:'无文本层，可选择 OCR 语言重审',no_text_after_ocr:'OCR 未识别到文字',
    incomplete_scan_grid:'存在未确认的网格，已保留整页 OCR',no_supported_scan_grid:'未确认完整网格',
    unassigned_scan_words:'部分词跨过格线，未分配到单元格',low_confidence_scan_cells:'有低置信度单元格，请核对原件',
    aligned_table_review:'该页存在根据文字对齐推断的表格，请核对列归属'};
  label.textContent='检查页与表';
  for(const page of item.page_report){
    const li=document.createElement('li');
    li.textContent=[`第 ${page.page} 页`,...page.warnings.map(code=>warnings[code]||code)].join(' · ');
    for(const part of item.extractions.filter(entry=>entry.source.page===page.page)){
      const snippet=document.createElement('pre'), method=document.createElement('small');
      method.textContent=sourceLabel(part.source);li.append(method);
      if(part.preview_rows){
        const wrap=document.createElement('div'), table=document.createElement('table'), caption=table.createCaption();
        wrap.className='source-table';caption.textContent='提取样本（最多四行、八列）';
        part.preview_rows.forEach((values,r)=>{
          const tr=table.insertRow();
          values.forEach((value,c)=>{
            const span=part.preview_spans?.[r]?.[c];
            if(span?.covered_by)return;
            const td=tr.insertCell();td.textContent=value;
            if(span?.row_span)td.rowSpan=Math.min(span.row_span,part.preview_rows.length-r);
            if(span?.column_span)td.colSpan=Math.min(span.column_span,values.length-c);
          });
        });
        wrap.append(table);li.append(wrap);
      }else{snippet.textContent=part.sample;li.append(snippet);}
    }
    pages.append(li);
  }
  details.append(label,pages);
  for(const link of item.continuation_candidates||[]){
    const candidate=document.createElement('p');candidate.className='meta';
    candidate.textContent=`续表候选 ${link.previous} → ${link.following}`;
    details.append(candidate);
  }
  row.append(details);
}
function readUploadFile(file){
  return new Promise((resolve,reject)=>{
    const reader=new FileReader();
    reader.onload=()=>resolve({name:file.name,base64:String(reader.result).split(',',2)[1]});
    reader.onerror=()=>reject(new Error('无法读取本地文件。'));
    reader.readAsDataURL(file);
  });
}
async function reviewLocalUpload(){
  clearLocalUpload();
  const version=localUploadVersion, dataset=$('upload-collection').value;
  const files=Array.from($('upload-files').files);
  const withdraw=$('upload-withdraw').value.split('\n').map(name=>name.trim()).filter(Boolean);
  if(!dataset)throw new Error('请先加载并选择本地资料集。');
  if(!files.length&&!withdraw.length)throw new Error('请选择文件或填写要撤回的资料。');
  if(files.length+withdraw.length>12||files.some(file=>!file.size||file.size>524288)
      ||files.reduce((total,file)=>total+file.size,0)>1048576)
    throw new Error('每次最多 12 项，每个文件 512 KiB，总计 1 MiB。');
  note('upload-status','正在提取资料并核对现有版本。');
  try{
    const ocrLanguages=[...$('upload-ocr').querySelectorAll('input:checked')].map(input=>input.value);
    const scanTables=Boolean(ocrLanguages.length&&$('upload-scan-tables').checked);
    const payload={dataset_id:dataset,files:await Promise.all(files.map(readUploadFile)),withdraw,
      pdf_options:{tables:$('upload-tables').checked,ocr_languages:ocrLanguages,scan_tables:scanTables,
        advanced_tables:scanTables&&$('upload-advanced-tables').checked}};
    if(version!==localUploadVersion)return;
    const plan=await api('/v1/local-upload/review',payload);
    if(version!==localUploadVersion)return;
    const labels={add:'新增',update:'更新',unchanged:'无变化',withdraw:'撤回',absent:'未找到现行版本'};
    for(const item of plan.changes){
      const row=document.createElement('li');
      row.textContent=`${labels[item.operation]} · ${item.name} · 写入 ${item.write.length} / 保留 ${item.keep.length} / 停用 ${item.retire.length}`;
      if(item.pages>1||item.name.toLowerCase().endsWith('.pdf')){
        const pages=document.createElement('small');
        const readPages=item.page_report?.filter(page=>page.method!=='omitted').length||0;
        pages.textContent=item.pages===undefined?'':` · 文本 ${readPages}/${item.pages} 页 · 表格 ${item.extractions?.filter(part=>part.source.table).length||0} 张`;
        row.append(pages);
      }
      if(item.retire_sources.length){
        const retired=document.createElement('small');
        retired.textContent=' · 停用来源 '+item.retire_sources.join('、');
        row.append(retired);
      }
      if(item.page_report)drawExtractionReview(row,item);
      $('upload-plan').append(row);
    }
    localUpload={payload,approval:plan.approval};
    $('upload-apply').disabled=false;
    note('upload-status','已生成预审，可确认写入。');
  }catch(error){if(version===localUploadVersion)note('upload-status',error.message,true);}
}
async function applyLocalUpload(){
  if(!localUpload?.approval)return;
  const draft=localUpload;
  note('upload-status','正在提交资料修订。');
  try{
    const result=await api('/v1/local-upload/apply',{...draft.payload,approval:draft.approval});
    if(localUpload!==draft)return;
    localUpload={result};
    $('upload-open').hidden=!(result.records.length||result.kept_records?.length);
    $('upload-receipt').hidden=false;
    note('upload-status',`已${result.replayed?'恢复收据':'提交'} · 写入 ${result.records.length} / 保留 ${result.unchanged_parts} / 停用 ${result.retired}`);
  }catch(error){
    if(localUpload!==draft)return;
    if(error.code==='local_upload_review_changed'){
      localUpload=null;
      note('upload-status','目录已有更新，请重新预审。',true);
    }else note('upload-status',error.message,true);
  }
}
async function discoverPage(next, selection=[]) {
  const dataset=$('dataset').value.trim(),mode=$('scope-mode').value||'active',family=$('scope-family').value.trim(),language=$('scope-language').value.trim();
  if(!['active','new','all'].includes(mode))throw new Error('范围模式无效。');
  if(!dataset)throw new Error('请输入数据集 ID。');
  if(next&&(!discovery.cursor||dataset!==discovery.dataset||mode!==discovery.mode||family!==discovery.family||language!==discovery.language))throw new Error('范围已更改，请重新发现。');
  const cursor=next?discovery.cursor:null;
  if(!next)clearDiscovery();
  const data=await api('/v1/scope',{dataset_id:dataset,limit:16,active_only:mode==='active',new_only:mode==='new',...(family?{source_family:family}:{}),...(language?{language}:{}),...(cursor?{cursor}:{})});
  if($('dataset').value.trim()!==dataset||($('scope-mode').value||'active')!==mode||$('scope-family').value.trim()!==family||$('scope-language').value.trim()!==language){clearDiscovery();throw new Error('数据集或范围模式已更改，请重新发现。');}
  if(!Array.isArray(data.records)||data.records.length>16||!(data.next_cursor===null||typeof data.next_cursor==='string')){
    clearDiscovery();throw new Error('范围发现结果格式无效。');
  }
  const list=document.createElement('ul');
  for(const id of selection)discovery.selected.add(id);
  for(const record of data.records){
    if(!record||typeof record.id!=='string'||typeof record.index_state!=='string'){clearDiscovery();throw new Error('范围记录格式无效。');}
    const item=document.createElement('li'), label=document.createElement('label'), check=document.createElement('input');
    check.type='checkbox';check.checked=discovery.selected.has(record.id);
    check.addEventListener('change',()=>{$('cpu-preview-results').replaceChildren();$('cpu-lab-results').replaceChildren();$('research-results').replaceChildren();if(check.checked){const cap=mode==='new'?16:100;if(discovery.selected.size>=cap){check.checked=false;note('message',`此模式一次最多选择 ${cap} 条记录。`,true);return;}discovery.selected.add(record.id);}else discovery.selected.delete(record.id);note('scope-selection',`已选择 ${discovery.selected.size} 条记录。`);});
    const text=document.createElement('span');text.textContent=[record.source_record_id||record.id,record.source_family,record.language,record.index_state].filter(value=>typeof value==='string'&&value).join(' · ');
    label.append(check,text);item.append(label);list.append(item);
  }
  $('scope-results').replaceChildren(list);discovery.dataset=dataset;discovery.mode=mode;discovery.family=family;discovery.language=language;discovery.cursor=data.next_cursor;discovery.page=next?discovery.page+1:1;
  $('scope-next').disabled=!discovery.cursor;
  note('scope-selection',`已选择 ${discovery.selected.size} 条记录。`);
  note('evidence-scope',`资料集 ${dataset} · 当前选择范围可在「检索范围」调整。`);
  note('scope-status',`第 ${discovery.page} 页，${data.records.length} 条记录。仅显示当前授权的 train 审查元数据；模型兼容性和训练资格未评估。`);
  note('message','范围发现不会更改服务启动时的查询快照。');
}
function clearComparison(){
  $('comparison-output').replaceChildren();
}
function downloadText(name,text,type='text/plain'){
  const link=document.createElement('a');
  link.href=URL.createObjectURL(new Blob([text],{type}));link.download=name;link.click();
  setTimeout(()=>URL.revokeObjectURL(link.href),1000);
}
function drawRelevance(dialog, references, pool){
  const heading=document.createElement('h3');heading.textContent='盲评检索片段';
  const guide=document.createElement('p');guide.textContent='按相关性标记片段。此处隐藏排名和检索引擎。';
  const labeled=document.createElement('p');labeled.setAttribute('aria-live','polite');
  const inspection=document.createElement('div');inspection.setAttribute('aria-live','polite');
  const controls=new Map(), records=document.createElement('ol');
  function readGrades(){
    return Object.fromEntries([...controls].filter(([,select])=>select.value!=='').map(([id,select])=>[id,Number(select.value)]));
  }
  function update(){
    labeled.textContent=`已标注 ${Object.keys(readGrades()).length} / ${pool.pool_size}`;
    inspection.replaceChildren();
  }
  for(const [index, item] of pool.pool.entries()){
    const row=document.createElement('li'), title=document.createElement('strong'), excerpt=document.createElement('pre');
    title.textContent=item.source||item.chunk_id;
    excerpt.textContent=item.excerpt+(item.excerpt_truncated?'…':'');
    const label=document.createElement('label'), select=document.createElement('select');
    label.textContent=`片段 ${index+1} 相关性 `;
    for(const [value,text] of [['','未标注'],['0','无关'],['1','部分相关'],['2','直接回答']]){
      const option=document.createElement('option');option.value=value;option.textContent=text;select.append(option);
    }
    label.append(select);row.append(title,excerpt,label);records.append(row);
    controls.set(item.chunk_id,select);select.addEventListener('change',update);
  }
  const cutoffLabel=document.createElement('label'), cutoff=document.createElement('input');
  cutoff.type='number';cutoff.min='1';cutoff.max='25';cutoff.value=String(Math.max(1,Math.min(pool.cutoff,pool.pool_size)));
  cutoffLabel.textContent='评估前 K 个结果 ';cutoffLabel.append(cutoff);cutoff.addEventListener('input',update);
  const fileLabel=document.createElement('label'), file=document.createElement('input');
  file.type='file';file.accept='.json,application/json';fileLabel.textContent='导入已导出的标注 ';fileLabel.append(file);
  file.addEventListener('change',async()=>{
    const saved=file.files?.[0];if(!saved)return;
    const epoch=viewEpoch;
    try{
      if(saved.size>256*1024)throw new Error('标注文件超过上限。');
      const report=JSON.parse(await saved.text());if(epoch!==viewEpoch||!dialog.open)return;
      if(report.schema!==pool.schema||report.snapshot_id!==pool.snapshot_id||report.query_sha256!==pool.query_sha256||
         report.baseline_publication_id!==pool.baseline_publication_id||report.candidate_publication_id!==pool.candidate_publication_id)
        throw new Error('此标注文件与当前查询或发布结果不匹配。');
      const entries=Object.entries(report.grades||{});
      if(!entries.length||entries.some(([id,grade])=>!controls.has(id)||![0,1,2].includes(grade)))
        throw new Error('标注包含未知片段或无效等级。');
      for(const select of controls.values())select.value='';
      for(const [id,grade] of entries)controls.get(id).value=String(grade);
      if(Number.isInteger(report.cutoff)&&report.cutoff>=1&&report.cutoff<=25)cutoff.value=String(report.cutoff);
      update();
    }catch(error){if(dialog.open)inspection.textContent=error.message;}
    finally{file.value='';}
  });
  const evaluate=button('计算检索指标',async()=>{
    const grades=readGrades();if(!Object.keys(grades).length)throw new Error('请至少标注一个片段。');
    if(!cutoff.checkValidity()||!cutoff.value)throw new Error('K 必须在 1 到 25 之间。');
    const report=await applyToCurrentView('/v1/query/review',{...references,cutoff:Number(cutoff.value),grades},value=>value);
    if(!dialog.open)return;
    if(Number(cutoff.value)!==report.cutoff||JSON.stringify(readGrades())!==JSON.stringify(grades))return;
    const metrics=[['已标注覆盖率','judged_at_k'],['P','precision_at_k'],['候选池召回率','pooled_recall_at_k'],
      ['RR','reciprocal_rank_at_k'],['nDCG','ndcg_at_k']];
    const verdict=document.createElement('p');
    verdict.textContent=report.complete_pool?'候选池已全部标注。':'候选池还有未标注片段，指标可能随标注变化。';
    const table=document.createElement('table');
    const header=table.insertRow();
    for(const label of [`指标 @${report.cutoff}`,'基线','候选','候选减基线']){
      const cell=document.createElement('th');cell.scope='col';cell.textContent=label;header.append(cell);
    }
    const format=value=>value===null?'—':value.toFixed(3);
    for(const [label,key] of metrics){
      const row=table.insertRow(), left=report.baseline[key], right=report.candidate[key];
      for(const value of [label,format(left),format(right),format(left===null||right===null?null:right-left)])
        row.insertCell().textContent=value;
    }
    inspection.replaceChildren(verdict,table,
      button('导出标注与评估 JSON',async()=>downloadText('newera-relevance-review.json',JSON.stringify({...report,baseline_request_id:references.baseline.request_id,
        candidate_request_id:references.candidate.request_id},null,2),'application/json')),
      ...Object.entries(report.trec).map(([key,text])=>button(`下载 TREC ${key}`,async()=>downloadText(`newera-${key}.txt`,text))));
  });
  const close=document.createElement('button');close.textContent='关闭盲评';close.type='button';
  close.addEventListener('click',()=>dialog.close());
  dialog.addEventListener('close',()=>dialog.remove(),{once:true});
  dialog.setAttribute('aria-label','盲评检索片段');
  dialog.append(heading,guide,close,labeled,records,cutoffLabel,fileLabel,evaluate,inspection);update();
}
function drawComparison(report){
  clearComparison();
  const output=$('comparison-output');
  const summary=document.createElement('p');
  summary.textContent=`基线 ${report.baseline_count} 块 · 候选 ${report.candidate_count} 块 · 共同 ${report.shared_count} 块、${report.shared_record_count} 条记录。`+
    (report.same_query?' 两次检索使用同一问题。':' 两次检索使用不同问题。');
  output.append(summary);
  const changes=document.createElement('ul');
  for(const row of report.changes){
    const item=document.createElement('li');
    item.textContent=`${row.source||row.chunk_id} · ${row.baseline?.rank??'未命中'} → ${row.candidate?.rank??'未命中'}`+
      (row.candidate?.branches?.length?' · '+row.candidate.branches.join(', '):'');
    changes.append(item);
  }
  if(report.same_query){
    output.append(button('盲评相关性',async()=>{
      const references={baseline:{...state.baseline},candidate:{...ref()}};
      const pool=await applyToCurrentView('/v1/query/review',references,value=>value);
      const dialog=document.createElement('dialog');
      dialog.className='review-dialog';drawRelevance(dialog,references,pool);
      output.append(dialog);dialog.showModal();
    }));
  }
  output.append(changes,button('导出对照 JSON',async()=>{
    downloadText('newera-retrieval-comparison.json',JSON.stringify(report,null,2),'application/json');
  }));
}
function resetFor(refValue) {
  viewEpoch++;
  state.ref=refValue; state.hits=[]; state.candidate=null;
  state.bundleClaims=[];state.bundleSpans=[];
  $('bundle-claim-text').value='';$('bundle-count').textContent='尚未收集引用。';
  $('bundle-metric-links').value='';
  $('bundle-output').textContent='';$('bundle-output').classList.add('hidden');
  $('candidate-id').value=''; $('candidate-receipt').value=''; $('candidate-output').textContent='';
  $('candidate-output').classList.add('hidden'); $('inspect-output').textContent=''; $('inspect-output').classList.add('hidden');
  $('graph-panel').classList.add('hidden'); $('graph-canvas').replaceChildren(); $('graph-detail').textContent='';
  $('context-panel').classList.add('hidden'); $('context-results').replaceChildren(); $('code-graph-bindings').value='';
  $('code-relation-target-id').value=''; $('code-relation-target-symbol').value=''; $('code-relation-target-filter').value='';
  $('query-id').value=refValue?.request_id||''; $('publication-id').value=refValue?.publication_id||'';
  $('results').replaceChildren();
  clearComparison();
}
function resetForSnapshotChange() {
  const query=$('query-id').value, publication=$('publication-id').value;
  resetFor(null);$('query-id').value=query;$('publication-id').value=publication;
}
function clearHistory(){history.cursor=null;history.page=0;$('history-results').replaceChildren();$('history-status').textContent='';$('history-next').disabled=true;}
async function loadHistory(next){
  if(next&&!history.cursor)throw new Error('没有下一页。');
  const cursor=next?history.cursor:null;
  if(!next)clearHistory();
  const data=await api('/v1/query/jobs',{limit:16,...(cursor?{before:cursor}:{})});
  if(!Array.isArray(data.jobs)||data.jobs.length>16||!(data.next_cursor===null||/^[0-9a-f]{32}$/.test(data.next_cursor)))
    {clearHistory();throw new Error('作业列表格式无效。');}
  const box=$('history-results');box.replaceChildren();
  for(const job of data.jobs){
    if(!job||typeof job.request_id!=='string'||!/^[0-9a-f]{32}$/.test(job.request_id)||typeof job.state!=='string'||!Number.isFinite(job.created_at)||Math.abs(job.created_at)>8640000000000)
      {clearHistory();throw new Error('作业记录格式无效。');}
    const row=document.createElement('div');row.className='history-item';
    const label=document.createElement('span');label.textContent=new Date(job.created_at*1000).toLocaleString()+' · '+job.state+' · '+job.request_id;row.append(label);
    row.append(button('查看并恢复',async()=>{
      $('query-id').value=job.request_id;$('publication-id').value='';
      const status=await api('/v1/query/status/'+job.request_id);
      if(status.publication_state==='published'&&typeof status.publication_id==='string'){
        await load({request_id:job.request_id,publication_id:status.publication_id});
      }else{show('inspect-output',status);note('message',(status.state==='not_started'||status.state==='queued')&&status.resume_candidate?'该请求尚未启动，可尝试继续；服务会重新验证。':'该作业尚无可恢复的已发布结果。');}
    }));box.append(row);
  }
  history.cursor=data.next_cursor;history.page=next?history.page+1:1;$('history-next').disabled=!history.cursor;
  note('history-status',`第 ${history.page} 页，${data.jobs.length} 项；列表状态未经当前授权核验。`);
}
async function readContext(anchor, radius, offset, assemble, symbol){
  const ticket=viewTicket(), reference={...ref()};
  const page=await api('/v1/query/context',{...reference,chunk_id:anchor,radius,offset,assemble,definition_symbol:symbol,fit_budget:true});
  checkView(ticket);
  if(!state.ref||state.ref.request_id!==reference.request_id||state.ref.publication_id!==reference.publication_id)
    throw new Error('访问状态已变化，请重新请求上下文。');
  drawContext(page,anchor);note('message',page.budget_truncated?'上下文因字节预算缩小，可用上一页或下一页继续查看；语义相关性仍需审查。':'相邻块已核对存储切片；语义相关性仍需审查。');
}
function drawContext(data, anchor){
  const definitionLabels={not_requested:'未请求定义检查',target_not_in_page_anchor:'当前页不含目标锚点',parser_confirmed_in_excerpt:'锚点内解析到定义名称',definition_outside_anchor:'片段中有同名定义，但名称不在锚点内',not_confirmed_in_excerpt:'解析后未确认目标定义',unsupported_symbol_syntax:'符号语法不受定义检查支持',unsupported_language:'来源语言不受定义检查支持',excerpt_exceeds_parser_budget:'片段超过定义解析预算',declaration_pattern_absent:'未发现声明格式，未运行解析',parser_timeout:'解析超时',parser_failed:'解析器失败',parser_budget_exhausted:'解析时间预算耗尽',incomplete_or_invalid_excerpt:'片段不完整或语法无效'};
  $('context-panel').classList.add('hidden');$('context-results').replaceChildren();
  if(data?.context_status!=='source_slice_verified_unranked'||data.anchor_chunk_id!==anchor
      ||data.publication_id!==ref().publication_id||!Number.isInteger(data.offset)||!Number.isInteger(data.radius)
      ||data.radius<0||data.radius>32||Math.abs(data.offset)>1000000||!Array.isArray(data.chunks)
      ||!data.chunks.length||data.chunks.length>65||data.chunks.length>2*data.radius+1
      ||typeof data.budget_truncated!=='boolean'
      ||![data.previous_offset,data.next_offset].every(x=>x===null||(Number.isInteger(x)&&Math.abs(x)<=1000000)))
    throw new Error('上下文结果格式无效。');
  for(const chunk of data.chunks){
    if(!chunk||typeof chunk.id!=='string'||typeof chunk.content!=='string'||!Number.isInteger(chunk.ordinal_offset)
        ||Math.abs(chunk.ordinal_offset-data.offset)>data.radius||typeof chunk.content_sha256!=='string')throw new Error('上下文分块格式无效。');
    const card=document.createElement('article');card.className='hit';
    const title=document.createElement('div');title.className='hit-title';title.textContent=chunk.ordinal_offset===0?'命中块':`相邻块 ${chunk.ordinal_offset>0?'+':''}${chunk.ordinal_offset}`;card.append(title);
    const meta=document.createElement('div');meta.className='meta';meta.textContent=`字符 ${chunk.start_char}–${chunk.end_char} · 摘要 ${chunk.content_sha256} · ${chunk.id}`;card.append(meta);
    const text=document.createElement('pre');text.textContent=chunk.content;card.append(text);$('context-results').append(card);
  }
  if(data.assembled_context){const part=data.assembled_context;
    if(part.definition_completeness!=='not_evaluated'||part.semantic_support!=='not_evaluated'||!['contiguous_source_verified','not_contiguous'].includes(part.status))throw new Error('组装上下文格式无效。');
    const card=document.createElement('article');card.className='hit';const title=document.createElement('div');title.className='hit-title';title.textContent='连续原文片段';card.append(title);
    if(part.status==='not_contiguous'){const msg=document.createElement('div');msg.textContent='相邻块之间存在缺口，未生成连续片段。';card.append(msg);}
    else{if(typeof part.content!=='string'||Array.from(part.content).length>131072||!Number.isInteger(part.start_char)||!Number.isInteger(part.end_char)||part.end_char-part.start_char!==Array.from(part.content).length||typeof part.content_sha256!=='string'||!/^[0-9a-f]{64}$/.test(part.content_sha256)||!Array.isArray(part.chunk_ids)||part.chunk_ids.length!==data.chunks.length||new Set(part.chunk_ids).size!==part.chunk_ids.length||part.chunk_ids.some(id=>!data.chunks.some(x=>x.id===id))||!Object.hasOwn(definitionLabels,part.definition_status))throw new Error('组装片段格式无效。');
      const meta=document.createElement('div');meta.className='meta';meta.textContent=`字符 ${part.start_char}–${part.end_char} · 摘要 ${part.content_sha256} · ${definitionLabels[part.definition_status]}；完整定义与语义支持未评估。`;card.append(meta);const text=document.createElement('pre');text.textContent=part.content;card.append(text);}
    $('context-results').append(card);
  }
  const nav=document.createElement('div');nav.className='row';
  for(const [label,offset] of [['上一页',data.previous_offset],['下一页',data.next_offset]]){
    if(offset!==null)nav.append(button(label,async()=>{
      await readContext(anchor,data.radius,offset,Boolean(data.assembled_context),data.definition_symbol??null);
    }));
  }
  $('context-results').append(nav);
  $('context-panel').classList.remove('hidden');
}
function drawLineage(data) {
  $('graph-panel').classList.add('hidden'); $('graph-canvas').replaceChildren(); $('graph-detail').textContent='';
  const graph=data?.impact;
  if(!graph||!Array.isArray(graph.nodes)||!Array.isArray(graph.edges)||graph.nodes.length>100||graph.edges.length>200)
    throw new Error('血缘结果格式或范围无效。');
  const byId=new Map();
  for(const node of graph.nodes){if(!node||typeof node.id!=='string'||node.id.length>512||byId.has(node.id))throw new Error('血缘节点身份无效。');byId.set(node.id,node);}
  if(!byId.has(graph.source))throw new Error('血缘起点缺失。');
  for(const edge of graph.edges){if(!edge||!byId.has(edge.source)||!byId.has(edge.target)||typeof edge.predicate!=='string'||edge.predicate.length>128)throw new Error('血缘关系端点无效。');}
  const labels={record:'记录',index_chunk:'索引块',dense_vector:'向量'},groups=[[],[],[],[]];
  for(const node of graph.nodes){const i=node.kind==='record'?0:node.kind==='index_chunk'?1:node.kind==='dense_vector'?2:3;groups[i].push(node);}
  const ns='http://www.w3.org/2000/svg';
  function svg(tag,attrs={}){const e=document.createElementNS(ns,tag);for(const [k,v] of Object.entries(attrs))e.setAttribute(k,String(v));return e;}
  const size=Math.max(180,70+Math.max(...groups.map(g=>g.length))*54), chart=svg('svg',{viewBox:`0 0 960 ${size}`,width:960,height:size,role:'group','aria-label':'返回证据的局部血缘图'});
  const positions=new Map(), renderedNodes=new Map(), renderedEdges=[];
  groups.forEach((nodes,column)=>{const label=svg('text',{x:24+column*235,y:26,class:'graph-heading'});label.textContent=['记录','索引块','向量','其他'][column];chart.append(label);nodes.forEach((node,i)=>positions.set(node.id,{x:24+column*235,y:48+i*54}));});
  function activate(el,callback){el.addEventListener('click',callback);el.addEventListener('keydown',event=>{if(event.key==='Enter'||event.key===' '){event.preventDefault();callback();}});}
  function select(id, detail){for(const [key,el] of renderedNodes)el.classList.toggle('selected',key===id);for(const item of renderedEdges)item.el.classList.toggle('selected',id!==null&&(item.edge.source===id||item.edge.target===id));show('graph-detail',detail);}
  for(const edge of graph.edges){const a=positions.get(edge.source),b=positions.get(edge.target), el=svg('g',{class:'graph-edge',tabindex:0,role:'button','aria-label':`关系 ${edge.predicate}`});const line=svg('line',{x1:a.x+188,y1:a.y+18,x2:b.x,y2:b.y+18});el.append(line);const title=svg('title');title.textContent=`${edge.source} → ${edge.predicate} → ${edge.target}`;el.append(title);activate(el,()=>select(null,edge));chart.append(el);renderedEdges.push({edge,el});}
  for(const node of graph.nodes){const pos=positions.get(node.id),el=svg('g',{class:'graph-node',tabindex:0,role:'button','aria-label':`${labels[node.kind]||'节点'} ${node.id}`});el.append(svg('rect',{x:pos.x,y:pos.y,width:188,height:36,rx:7}));const text=svg('text',{x:pos.x+10,y:pos.y+23});text.textContent=`${labels[node.kind]||'节点'} · ${node.id.slice(-10)}`;el.append(text);const title=svg('title');title.textContent=node.id;el.append(title);activate(el,()=>select(node.id,node));chart.append(el);renderedNodes.set(node.id,el);}
  $('graph-canvas').replaceChildren(chart);$('graph-panel').classList.remove('hidden');$('graph-detail').classList.add('hidden');
  const clipped=graph.node_limit_reached||graph.hop_limit_reached;
  note('graph-summary',`仅本次返回证据：${graph.nodes.length} 个节点、${graph.edges.length} 条关系。${clipped?'遍历已截断。':'未报告遍历截断。'} 不代表完整来源图或模型影响。`,Boolean(clipped));
  select(graph.source,byId.get(graph.source));
}
function selectedEvidenceSpan(element, hit, selection) {
  const content=String(hit.content||''), points=Array.from(content);
  if(!Number.isSafeInteger(hit.start_char)||hit.start_char<0||!points.length)throw new Error('证据块内容或位置无效。');
  let offset=0,quote=points.slice(0,64).join('');
  if(selection&&!selection.isCollapsed){
    if(selection.rangeCount!==1)throw new Error('请只选择一个连续的原文片段。');
    const range=selection.getRangeAt(0);
    if(!element.contains(range.startContainer)||!element.contains(range.endContainer))
      throw new Error('请在当前证据块内选择原文。');
    const prefix=document.createRange();prefix.selectNodeContents(element);prefix.setEnd(range.startContainer,range.startOffset);
    offset=Array.from(prefix.toString()).length;quote=range.toString();
    const selected=Array.from(quote);
    if(!selected.length||selected.length>4096||points.slice(offset,offset+selected.length).join('')!==quote)
      throw new Error('所选原文无效或超过 4096 字符。');
  }
  return {chunk_id:hit.id,quote,start_char:hit.start_char+offset,end_char:hit.start_char+offset+Array.from(quote).length};
}
function draw(data) {
  state.hits=data.hits||[]; const box=$('results');box.replaceChildren();
  if(!state.hits.length){const p=document.createElement('p');p.className='empty';p.textContent='当前范围没有返回证据。';box.append(p);return;}
  for(const [i,hit] of state.hits.entries()) {
    const card=document.createElement('article');card.className='hit';
    const title=document.createElement('div');title.className='hit-title';title.textContent=(i+1)+'. '+String(hit.citation?.record_id||hit.record_stable_id||'记录');card.append(title);
    const meta=document.createElement('div');meta.className='meta';meta.textContent='记录 '+String(hit.record_stable_id)+' · 字符 '+String(hit.start_char)+'–'+String(hit.end_char)+' · 摘要 '+String(hit.content_sha256);card.append(meta);
    if(Number.isInteger(hit.branch_ranks?.tantivy_sparse)){
      const sparse=document.createElement('p');sparse.className='muted subtle';sparse.textContent='Tantivy 关键词召回 · 第 '+hit.branch_ranks.tantivy_sparse+' 位';card.append(sparse);
    }
    if(hit.han_path_hint?.status==='unverified_transliteration_path_hint'){
      const hint=document.createElement('p');hint.className='muted subtle';hint.textContent='拼音路径线索：'+String(hit.han_path_hint.term)+'；并非翻译或语义确认。';card.append(hint);
    }
    if(hit.selection_reason==='textual_definition_header_unverified'){
      const hint=document.createElement('p');hint.className='muted subtle';hint.textContent='按文本定义头选择；语法完整性与语义相关性尚未确认。';card.append(hint);
    }
    if(hit.selection_reason==='textual_cpp_declaration_header_unverified'){
      const hint=document.createElement('p');hint.className='muted subtle';hint.textContent='按 C++ 声明头文本选择；语法、完整性与语义尚未确认。';card.append(hint);
    }
    if(hit.selection_reason==='lexical_dense_consensus_unverified'){
      const hint=document.createElement('p');hint.className='muted subtle';hint.textContent='按词法与向量排序一致性选择；语义相关性尚未确认。';card.append(hint);
    }
    const text=document.createElement('pre');text.textContent=String(hit.content||'');card.append(text);
    const row=document.createElement('div');row.className='row';
    row.append(button('查看血缘',async()=>{await applyToCurrentView('/v1/query/lineage',{...ref(),record_id:hit.record_stable_id},result=>{drawLineage(result);note('message','血缘仅覆盖本次返回的证据。');});}));
    row.append(button('查看 Python 定义片段',async()=>{await applyToCurrentView('/v1/query/python-fragments',
      {...ref(),record_id:hit.record_stable_id},result=>{
        if(result?.schema!=='newera-scoped-query-python-fragments-v1'||result.fragment?.record_id!==hit.record_stable_id
           ||result.fragment?.definition_completeness!=='not_evaluated'||!Array.isArray(result.fragment?.definitions))
          throw new Error('定义片段结果格式无效。');
        show('inspect-output',result);note('message','片段位置相对当前记录，完整定义及上游文件真实性尚未评估。');
      });}));
    row.append(button('发现代码图符号',async()=>{await applyToCurrentView('/v1/query/code-symbols',
      {...ref(),record_id:hit.record_stable_id,graph_name:selectedCodeGraphName()},result=>{
        if(result?.schema!=='newera-scoped-query-code-symbols-v1'||result.record_id!==hit.record_stable_id
           ||typeof result.truncated!=='boolean'||!Array.isArray(result.symbols)||result.symbols.length>50
           ||result.symbols.some(item=>!item||typeof item.symbol!=='string'||item.record_id!==hit.record_stable_id))
          throw new Error('代码图符号结果格式无效。');
        const existing=$('code-graph-bindings').value.trim();
        const lines=[...new Set([...(existing?existing.split(/\r?\n/):[]),
                                  ...result.symbols.map(item=>`${i+1} ${item.symbol}`)])];
        if(lines.length>100)throw new Error('映射超过 100 项，请先精简已有符号。');
        $('code-graph-bindings').value=lines.join('\n');
        show('inspect-output',result);note('message',!result.symbols.length?'未发现可列出的符号，来源缓存未在本次空结果中核验。':result.truncated?'已加入前 50 个核验符号；结果已截断。':'已加入当前记录的核验符号。');
      });}));
    row.append(button('查看相邻上下文',async()=>{const radius=Number($('context-radius').value),assemble=$('context-assemble').checked,symbol=$('context-symbol').value.trim()||null;if(![1,2,4,8,16,32].includes(radius)||(!assemble&&symbol))throw new Error('请选择有效范围；检查符号时需开启连续原文组装。');await readContext(hit.id,radius,0,assemble,symbol);}));
    row.append(button('核验选中原文（未选择则核验开头）',async()=>{const span=selectedEvidenceSpan(text,hit,window.getSelection());await applyToCurrentView('/v1/query/evidence',{...ref(),spans:[span]},result=>{show('inspect-output',result);note('message','逐字匹配不代表语义支持。');});}));
    row.append(button('将片段加入证据包',async()=>{
      const claimText=$('bundle-claim-text').value.trim();
      if(!claimText)throw new Error('请先填写这条原文要核对的claim描述。');
      if(state.bundleClaims.length>=50)throw new Error('一个证据包最多包含50条claim。');
      const span=selectedEvidenceSpan(text,hit,window.getSelection());
      const digest=await crypto.subtle.digest('SHA-256',new TextEncoder().encode(span.quote));
      const spanSha256=Array.from(new Uint8Array(digest),value=>value.toString(16).padStart(2,'0')).join('');
      const spanIndex=state.bundleSpans.length;
      state.bundleSpans.push(span);
      state.bundleClaims.push({claim_id:'quote-'+hex(),claim_text:claimText,kind:'source_quote',
        required_record_ids:[hit.record_stable_id],span_request_index:spanIndex,expected_span_sha256:spanSha256});
      $('bundle-claim-text').value='';
      $('bundle-count').textContent=`已收集 ${state.bundleClaims.length} 条原文claim，涉及 ${new Set(state.bundleSpans.map(item=>item.chunk_id)).size} 个证据块。`;
      note('message','原文已加入当前发布的证据包草稿；发送前仍会由服务端重验。');
    }));
    row.append(button('聚焦此记录',async()=>{await applyToCurrentView('/v1/query/focus',{...ref(),record_ids:[hit.record_stable_id]},runQuery);}));
    row.append(button('排除此记录并重查',async()=>{await applyToCurrentView('/v1/query/exclude',{...ref(),record_ids:[hit.record_stable_id]},runQuery);}));
    card.append(row);box.append(card);
  }
}
async function load(refValue) {await applyToCurrentView('/v1/query/read',refValue,data=>{resetFor(refValue);draw(data);note('message','结果已重新核验当前授权。');});}
function jobActionNotice(job){
  const error=job?.error;
  if(!error||error.schema_version!=='newera-public-job-error-v1'||typeof error.stage!=='string'
      ||typeof error.reason!=='string'||typeof error.retryability!=='string'||typeof error.next_action!=='string'
      ||error.next_action.length>240||typeof error.next_action_id!=='string'||!/^[a-z0-9_]{1,64}$/.test(error.next_action_id))return '';
  return '下一步：'+error.next_action;
}
function queryFailureNotice(job) {
  const labels={failed:'作业失败',interrupted:'作业已中断',unknown:'作业状态未能确认'};
  const gpuFaultLabels={device_lost:'GPU 设备丢失',pcie_link_down:'GPU PCIe 链路中断',
    hip_unavailable:'ROCm/HIP 不可用',identity_changed:'GPU 身份变化',monitor_unavailable:'GPU 状态监视不可用'};
  const label=labels[job.state]||'查询未完成';
  const action=jobActionNotice(job);
  const fault=typeof job.gpu_fault==='string'&&Object.prototype.hasOwnProperty.call(gpuFaultLabels,job.gpu_fault)
    ?' '+gpuFaultLabels[job.gpu_fault]+'（'+job.gpu_fault+'）。':'';
  const inventory=job.artifact_inspection;
  const partialCount=inventory&&inventory.state==='partial_untrusted'&&Array.isArray(inventory.artifacts)
    ?inventory.artifacts.filter(item=>item&&item.state==='present_untrusted').length:0;
  const partial=partialCount>0?`发现 ${partialCount} 个未验收的部分产物，只能人工复核，不能作为成功结果。`
    :inventory&&inventory.state==='inspection_unavailable'?'部分产物清单无法安全读取。':'';
  return label+'。'+fault+(partial?partial+' ':'')+(action||'请求 ID 已保留，可稍后重新检查状态。');
}
async function runQuery(request) {
  const chosen=state.snapshot;
  if(chosen&&request.expected_snapshot_id&&request.expected_snapshot_id!==chosen.snapshot_id)throw new Error('结果属于其他快照，请先切回对应快照。');
  const id=hex(); resetFor(null); $('query-id').value=id;
  note('message','正在运行受监督查询；请求 ID 已显示，可在连接中断后用于查看状态。');
  const body={request_id:id,request:chosen?{...request,expected_snapshot_id:chosen.snapshot_id}:request};
  if(chosen)body.snapshot_run_id=chosen.run_id;
  const ticket=viewTicket();let job;
  try {job=await api('/v1/query',body);}
  catch(error) {
    if(error.status===422 && error.message.includes('tantivy_not_installed')) {
      throw new Error('当前服务未安装 Tantivy。请在服务环境中安装 newera-rag[tantivy] 后重启。');
    }
    if(error.status===503) {
      try {
        checkView(ticket);
        const observed=await api('/v1/query/status/'+id);checkView(ticket);
        if(observed.request_id===id&&observed.state==='succeeded'&&observed.publication_state==='published'
            &&typeof observed.publication_id==='string') {await load({request_id:id,publication_id:observed.publication_id});return;}
        if(observed.request_id===id&&['failed','interrupted','unknown'].includes(observed.state)) {
          show('inspect-output',observed);
          note('message',queryFailureNotice(observed),true);return;
        }
      } catch(statusError) {
        if(statusError.message==='访问状态已变化或查询结果已变化，请重新请求。')throw statusError;
      }
    }
    throw error;
  }
  checkView(ticket);
  if(job.state!=='succeeded'||job.publication_state!=='published') {
    let observed=job;
    if(['failed','interrupted','unknown'].includes(job.state)) {
      try {
        const current=await api('/v1/query/status/'+id);checkView(ticket);
        if(current.request_id===id&&['failed','interrupted','unknown'].includes(current.state))observed=current;
      } catch(statusError) {
        if(statusError.message==='访问状态已变化或查询结果已变化，请重新请求。')throw statusError;
      }
      show('inspect-output',observed);
      note('message',queryFailureNotice(observed),true);return;
    }
    show('inspect-output',observed);
    throw new Error('查询尚未得到确认，请按请求 ID 查看状态。');
  }
  await load({request_id:id,publication_id:job.publication_id});
}
$('connect').addEventListener('click',e=>action(e.currentTarget,async()=>{await api('/v1/health');note('message','已连接本机服务。健康状态不代表 GPU 或查询已就绪。');}));
$('clear-session-ids').addEventListener('click',()=>{try{sessionStorage.removeItem(SESSION_TASK_IDS_KEY);}catch{}for(const id of SESSION_TASK_ID_FIELDS){if($(id))$(id).value='';}note('session-resume-status','已清除当前标签页保存的作业/收据 ID。');});
$('ready-check').addEventListener('click',e=>action(e.currentTarget,async()=>{drawReadiness(await api('/v1/readiness'));note('message','已检查当前作业准入；这不是查询成功保证。');}));
$('dataset').addEventListener('input',()=>{clearDiscovery();clearCoverage();clearCoverageJobs();clearGuidedCoverage();['coverage-id-after','coverage-id-through','coverage-boundaries','coverage-shard-ids'].forEach(id=>$(id).value='');clearImportSources();});
$('token').addEventListener('input',()=>{clearAuthorizationState();});
$('coverage-boundaries').addEventListener('input',()=>{clearGuidedCoverage();$('coverage-shard-ids').value='';});
$('coverage-job-start').addEventListener('click',e=>action(e.currentTarget,async()=>{const dataset=$('dataset').value.trim();if(!dataset)throw new Error('请输入数据集 ID。');const id=hex();$('coverage-job-id').value=id;note('message','覆盖作业已提交；可用作业 ID 查询状态。');drawCoverageJob(await runCoverageWithProgress({dataset_id:dataset,run_id:id}));}));
$('coverage-plan-start').addEventListener('click',e=>action(e.currentTarget,async()=>{const dataset=$('dataset').value.trim(),target=Number($('coverage-plan-target').value);if(!dataset||!Number.isInteger(target)||target<1||target>102400)throw new Error('请输入数据集和有效的每分片目标条数。');clearGuidedCoverage();$('coverage-boundaries').value='';$('coverage-shard-ids').value='';const id=hex();$('coverage-job-id').value=id;drawCoverageJob(await runCoverageWithProgress({dataset_id:dataset,run_id:id,target_records:target}));}));
$('coverage-plan-read').addEventListener('click',e=>action(e.currentTarget,async()=>{const id=$('coverage-job-id').value.trim(),dataset=$('dataset').value.trim(),token=$('token').value.trim();clearGuidedCoverage();$('coverage-boundaries').value='';$('coverage-shard-ids').value='';if(!/^[0-9a-f]{32}$/.test(id)||!dataset)throw new Error('请输入数据集和计划作业 ID。');const plan=await api('/v1/scope/coverage/jobs/'+id+'/plan');if($('token').value.trim()!==token||$('dataset').value.trim()!==dataset||$('coverage-job-id').value.trim()!==id)throw new Error('访问状态已变化，请重新读取计划。');if(plan.run_id!==id||plan.dataset_id!==dataset||plan.current_authorization!=='rechecked'||!Array.isArray(plan.boundaries)||plan.boundaries.length>63||plan.boundaries.some(x=>typeof x!=='string'||!x||x.includes('\n')))throw new Error('授权计划格式无效。');$('coverage-boundaries').value=plan.boundaries.join('\n');if(plan.boundaries.length)guidedCoverage={planRunId:id,dataset,boundaries:[...plan.boundaries],jobs:[],next:0,pending:null};note('coverage-job-status',plan.boundaries.length?'已重查授权并填入边界，可逐片扫描。':'授权范围不需要分片，可直接扫描全量。');}));
$('coverage-guided-restore').addEventListener('click',e=>action(e.currentTarget,async()=>{const plan=guidedCoverage,token=$('token').value.trim(),raw=$('coverage-shard-ids').value,ids=raw.split('\n').map(x=>x.trim()).filter(Boolean);if(!plan||!ids.length||ids.length>plan.boundaries.length+1||ids.some(x=>!/^[0-9a-f]{32}$/.test(x))||new Set(ids).size!==ids.length)throw new Error('请先读取计划，再按范围顺序输入已完成的分片作业 ID。');await restoreGuidedPrefix(plan,ids,raw,token);}));
$('coverage-candidate-load').addEventListener('click',e=>action(e.currentTarget,()=>loadCoverageCandidates(false)));
$('coverage-candidate-next').addEventListener('click',e=>action(e.currentTarget,()=>loadCoverageCandidates(true)));
$('coverage-guided-next').addEventListener('click',e=>action(e.currentTarget,scanNextPlannedShard));
$('coverage-shard-start').addEventListener('click',e=>action(e.currentTarget,async()=>{const dataset=$('dataset').value.trim(),lower=$('coverage-id-after').value.trim()||null,upper=$('coverage-id-through').value.trim()||null;if(!dataset||(!lower&&!upper))throw new Error('请输入数据集及至少一个分片边界。');const id=hex();$('coverage-job-id').value=id;drawCoverageJob(await runCoverageWithProgress({dataset_id:dataset,run_id:id,id_after:lower,id_through:upper}));}));
$('coverage-job-resume').addEventListener('click',e=>action(e.currentTarget,async()=>{const previous=$('coverage-resume-id').value.trim(),dataset=$('dataset').value.trim(),lower=$('coverage-id-after').value.trim()||null,upper=$('coverage-id-through').value.trim()||null;if(!/^[0-9a-f]{32}$/.test(previous)||!dataset)throw new Error('请输入数据集与部分作业 ID。');const id=hex();$('coverage-job-id').value=id;note('message','正在复核并恢复部分覆盖作业。');drawCoverageJob(await runCoverageWithProgress({dataset_id:dataset,run_id:id,resume_run_id:previous,id_after:lower,id_through:upper}));}));
$('coverage-merge-start').addEventListener('click',e=>action(e.currentTarget,async()=>{const dataset=$('dataset').value.trim(),boundaries=$('coverage-boundaries').value.split('\n').map(x=>x.trim()).filter(Boolean),shards=$('coverage-shard-ids').value.split('\n').map(x=>x.trim()).filter(Boolean);if(!dataset||!boundaries.length||shards.length!==boundaries.length+1||shards.some(x=>!/^[0-9a-f]{32}$/.test(x)))throw new Error('请按范围顺序输入边界和完整分片作业 ID。');const id=hex();$('coverage-job-id').value=id;drawCoverageJob(await runCoverageWithProgress({dataset_id:dataset,run_id:id,boundaries:boundaries,shard_run_ids:shards}));}));
$('coverage-job-check').addEventListener('click',e=>action(e.currentTarget,async()=>{const id=$('coverage-job-id').value.trim();if(!/^[0-9a-f]{32}$/.test(id))throw new Error('请输入覆盖作业 ID。');drawCoverageJob(await api('/v1/scope/coverage/jobs/'+id));}));
$('coverage-jobs-load').addEventListener('click',e=>action(e.currentTarget,()=>loadCoverageJobs(false)));
$('coverage-jobs-next').addEventListener('click',e=>action(e.currentTarget,()=>loadCoverageJobs(true)));
$('coverage-load').addEventListener('click',e=>action(e.currentTarget,()=>loadCoverage(false)));
$('coverage-next').addEventListener('click',e=>action(e.currentTarget,()=>loadCoverage(true)));
$('upload-collections').addEventListener('click',e=>action(e.currentTarget,async()=>{
  clearLocalUpload();
  const [data,capabilities]=await Promise.all([api('/v1/local-upload/collections'),api('/v1/local-upload/capabilities')]);
  drawExtractionCapabilities(capabilities);
  $('upload-collection').replaceChildren();
  for(const collection of data.collections){
    const option=document.createElement('option');
    option.value=collection.dataset_id;
    option.textContent=collection.dataset_id+' · 有效期至 '+collection.review_until.slice(0,10);
    $('upload-collection').append(option);
  }
  note('upload-status',data.collections.length?'请选择资料集并添加文件。':'尚无授权资料集。请在本机运行 newera-governance --workspace PATH register-local --dataset MY_DOCS。');
}));
for(const id of ['upload-collection','upload-files','upload-withdraw','upload-tables','upload-scan-tables','upload-advanced-tables'])$(id).addEventListener('input',clearLocalUpload);
$('upload-review').addEventListener('click',e=>action(e.currentTarget,reviewLocalUpload));
$('upload-apply').addEventListener('click',e=>action(e.currentTarget,applyLocalUpload));
$('upload-open').addEventListener('click',e=>action(e.currentTarget,async()=>{
  const receipt=localUpload?.result;
  if(!receipt)return;
  $('dataset').value=receipt.dataset_id;$('dataset').dispatchEvent(new Event('input'));
  $('scope-mode').value='all';$('scope-family').value='';$('scope-language').value='';
  const batch=[...receipt.records,...(receipt.kept_records||[])].map(row=>row.record_id);
  await discoverPage(false,batch.length<=100?batch:[]);
  if(batch.length>100){
    $('scope-results').scrollIntoView({block:'center'});$('scope-results').focus();
    note('message','本批超过 100 条，请勾选要查证的记录。');return;
  }
  $('cpu-preview-query').scrollIntoView({block:'center'});
  $('cpu-preview-query').focus();
  note('evidence-scope',`已选本批的 ${batch.length} 条记录。可以查正文、扫描页或表格。`);
}));
$('upload-receipt').addEventListener('click',()=>{
  if(localUpload?.result)downloadText('newera-local-upload-receipt.json',JSON.stringify(localUpload.result,null,2),'application/json');
});
$('scope-mode').addEventListener('change',clearDiscovery);
$('scope-family').addEventListener('input',clearDiscovery);$('scope-language').addEventListener('input',clearDiscovery);
$('discover').addEventListener('click',e=>action(e.currentTarget,()=>discoverPage(false)));
$('scope-next').addEventListener('click',e=>action(e.currentTarget,()=>discoverPage(true)));
$('import-source-check').addEventListener('click',e=>action(e.currentTarget,()=>inspectImportSources(false)));
$('import-source-next').addEventListener('click',e=>action(e.currentTarget,()=>inspectImportSources(true)));
$('import-preview-status').addEventListener('click',e=>action(e.currentTarget,async()=>{
  const id=$('import-preview-id').value.trim();if(!/^[0-9a-f]{32}$/.test(id))throw new Error('请输入预览作业 ID。');
  drawImportPreview(await api('/v1/import/preview/'+id));
}));
$('import-commit').addEventListener('click',e=>action(e.currentTarget,async()=>{
  if(!state.importPreview||state.importPreview.id!==$('import-preview-id').value.trim()||!state.importPreview.sourceRef)
    throw new Error('请先查看带来源身份的已验证预览。');
  const id=hex();$('import-commit-id').value=id;note('message','正在提交审查导入；作业 ID 已保存。');
  drawImportCommit(await api('/v1/import/commit',{preview_id:state.importPreview.id,commit_id:id}));
}));
$('import-commit-status').addEventListener('click',e=>action(e.currentTarget,async()=>{
  const id=$('import-commit-id').value.trim();if(!/^[0-9a-f]{32}$/.test(id))throw new Error('请输入导入作业 ID。');
  drawImportCommit(await api('/v1/import/commit/'+id));
}));
$('import-commit-resume').addEventListener('click',e=>action(e.currentTarget,async()=>{
  const id=$('import-commit-id').value.trim();if(!/^[0-9a-f]{32}$/.test(id)||!state.importPreview)throw new Error('请先恢复预览并输入原导入作业 ID。');
  drawImportCommit(await api('/v1/import/commit',{preview_id:state.importPreview.id,commit_id:id}));
}));
$('import-replay').addEventListener('click',e=>action(e.currentTarget,async()=>{
  const previous=$('import-commit-id').value.trim();if(!/^[0-9a-f]{32}$/.test(previous))throw new Error('请输入已确认失败的导入作业 ID。');
  const id=hex();$('import-replay-source').value=previous;$('import-commit-id').value=id;
  note('message','正在核验并重放导入；新旧作业 ID 已保存。');
  drawImportCommit(await api('/v1/import/replay',{previous_commit_id:previous,commit_id:id}));
}));
$('import-replay-resume').addEventListener('click',e=>action(e.currentTarget,async()=>{
  const previous=$('import-replay-source').value.trim(),id=$('import-commit-id').value.trim();
  if(!/^[0-9a-f]{32}$/.test(previous)||!/^[0-9a-f]{32}$/.test(id))throw new Error('请输入原作业和重放作业 ID。');
  drawImportCommit(await api('/v1/import/replay',{previous_commit_id:previous,commit_id:id}));
}));
function verificationMessage(result){
  return Number.isInteger(result.verified_cells)?`已重新核验 ${result.verified_cells} 个单元格及来源。`:
    `已重新核验 ${result.verified_spans} 段原文及来源。`;
}
function drawCellTable(container, result, reference, query, session){
  const table=document.createElement('table'), caption=table.createCaption(), head=table.createTHead().insertRow();
  const scroller=document.createElement('div'), controls=document.createElement('div');
  const summary=document.createElement('p'), location=document.createElement('p'), map=document.createElement('div');
  scroller.className='source-table';controls.className='row';summary.className=location.className='meta';
  summary.setAttribute('role','status');
  caption.textContent=sourceLabel(result.source);
  const corner=document.createElement('th');corner.textContent='行 / 列';head.append(corner);
  for(let column=1;column<=result.source.columns;column++){
    const header=document.createElement('th');header.scope='col';header.textContent=String(column);head.append(header);
  }
  if(!session.selections.has(reference.record_id))session.selections.set(reference.record_id,new Map());
  const picked=session.selections.get(reference.record_id), terms=query.toLowerCase().match(/[\p{L}\p{N}]+/gu)||[];
  const coords=box=>result.source.bbox_units==='page_fraction'?box.map(value=>(100*value).toFixed(1)+'%').join(' / '):
    box.join(' / ')+' pt';
  map.className='scan-page-map';map.setAttribute('aria-hidden','true');map.hidden=true;
  const mapBox=box=>{
    const mark=document.createElement('span');
    mark.style.left=(box[0]*100)+'%';mark.style.top=(box[1]*100)+'%';
    mark.style.width=((box[2]-box[0])*100)+'%';mark.style.height=((box[3]-box[1])*100)+'%';
    map.append(mark);
  };
  function showPicked(position, row, column){
    const total=[...session.selections.values()].reduce((sum,selected)=>sum+selected.size,0);
    const sections=[...session.selections].filter(([,selected])=>selected.size);
    summary.textContent=total?`已选择 ${total} 个单元格，分布在 ${sections.length} 页，可核验或下载。`:
      '选择有文字的单元格后可核验或下载（最多 16 个）。';
    location.textContent=position?.bbox?`第 ${row} 行第 ${column} 列 · 位置（左、上、右、下） ${coords(position.bbox)}`+
      (position.row_span||position.column_span?` · 跨 ${position.row_span||1} 行 × ${position.column_span||1} 列`:'')+
      (position.location_kind==='recognized_text'?' · 坐标定位识别文字':'')+
      (Number.isFinite(position.mean_word_confidence)?` · OCR ${position.mean_word_confidence}%`:''):
      `页内表格区域 ${coords(result.source.bbox)}`;
    map.replaceChildren();map.hidden=!(position?.bbox&&result.source.bbox_units==='page_fraction');
    if(!map.hidden){mapBox(result.source.bbox);mapBox(position.bbox);}
  }
  showPicked();
  const body=table.createTBody();
  result.rows.forEach((values,r)=>{
    const tr=body.insertRow(), header=document.createElement('th');
    header.scope='row';header.textContent=String(r+1);tr.append(header);
    values.forEach((value,c)=>{
      const position=result.cell_locations?.[r]?.[c];
      if(position?.covered_by)return;
      const td=tr.insertCell();
      if(position?.row_span)td.rowSpan=position.row_span;
      if(position?.column_span)td.colSpan=position.column_span;
      if(!value?.trim())return;
      const cell=document.createElement('button'), row=r+1,column=c+1,key=`${row}:${column}`;
      cell.type='button';cell.className='cell-choice';cell.textContent=value;
      cell.setAttribute('aria-label',`第 ${row} 行第 ${column} 列 ${value}`);cell.setAttribute('aria-pressed',String(picked.has(key)));
      td.classList.toggle('cell-match',terms.some(term=>value.toLowerCase().includes(term)));
      cell.addEventListener('click',()=>{
        const active=[...session.selections].filter(([,selected])=>selected.size);
        if(!picked.has(key)&&active.reduce((sum,[,selected])=>sum+selected.size,0)>=16){
          summary.textContent='一次最多选择 16 个单元格。';return;
        }
        if(!picked.size&&active.length>=4){summary.textContent='一次最多选择四页证据。';return;}
        if(picked.has(key))picked.delete(key);else picked.set(key,[row,column]);
        cell.setAttribute('aria-pressed',String(picked.has(key)));
        showPicked(position,row,column);
      });
      td.append(cell);
    });
  });
  async function cellDescriptor(){
    const sections=[...session.selections].filter(([,picked])=>picked.size)
      .map(([record_id,cells])=>({record_id,cells:[...cells.values()]}));
    if(!sections.length)throw new Error('请先选择有文字的单元格。');
    const payload=sections.length===1?sections[0]:{sections};
    const pack=await api('/v1/query/table/evidence',{dataset_id:reference.dataset_id,...payload});
    return {dataset_id:reference.dataset_id,record_ids:sections.map(section=>section.record_id),pack};
  }
  controls.append(button('核验所选单元格',async()=>{
    const ticket=viewTicket(), descriptor=await cellDescriptor();checkView(ticket);
    const verified=await api('/v1/query/verify-evidence-pack',descriptor);checkView(ticket);
    note('pack-verification',verificationMessage(verified));
    $('evidence-verify').scrollIntoView({block:'center'});
  }),button('下载单元格证据',async()=>{
    const ticket=viewTicket(), descriptor=await cellDescriptor();checkView(ticket);
    downloadText('newera-table-cells.json',JSON.stringify(descriptor,null,2),'application/json');
  }));
  const navigation=document.createElement('div');navigation.className='row';
  for(const candidate of result.continuations||[]){
    navigation.append(button(`查看第 ${candidate.page} 页续表候选`,async()=>{
      const ticket=viewTicket();
      const next={dataset_id:reference.dataset_id,record_id:candidate.record_id};
      const table=await api('/v1/query/table',{...next,record_ids:session.scope});
      checkView(ticket);if(container.isConnected)drawCellTable(container,table,next,query,session);
    }));
  }
  if(navigation.childElementCount){
    const tip=document.createElement('p');tip.className='meta';
    tip.textContent='候选依据为相邻页、重复表头和列位置。切页时保留已选单元格。';
    navigation.prepend(tip);
  }
  scroller.append(table);container.replaceChildren(navigation,scroller,summary,location,map,controls);
}

$('cpu-lookup-mode').addEventListener('change',event=>{
  const text=event.target.value==='text';
  for(const id of ['cpu-preview-tantivy','cpu-preview-bm25s','cpu-contextual','cpu-aliases'])$(id).disabled=!text;
  $('cpu-lookup-fuzzy').disabled=text;
  $('cpu-preview-results').replaceChildren();
});
$('cpu-preview-run').addEventListener('click',event=>action(event.currentTarget,async()=>{
  const query=$('cpu-preview-query').value.trim();
  const dataset=discovery.dataset, ids=[...discovery.selected];
  if(!dataset||!ids.length||$('dataset').value.trim()!==dataset)
    throw new Error('请先发现并选择本次要审查的记录。');
  if(!query)throw new Error('请输入关键词、文件名或符号。');
  const mode=$('cpu-lookup-mode').value;
  const output=$('cpu-preview-results');output.replaceChildren();
  const perRecord=$('cpu-max-per-record');
  if(!perRecord.checkValidity())throw new Error('每条记录的上限应为 1 到 25。');
  const packBudget=$('cpu-evidence-budget');
  if(!packBudget.checkValidity())throw new Error('证据预算应为 256 到 8192 字节。');
  const aliases=$('cpu-aliases').value.split(/\r?\n/).map(value=>value.trim()).filter(Boolean);
  if(mode==='text'&&(aliases.length>3||aliases.some(value=>value.length>128)))
    throw new Error('最多三条查询别名，每条不超过 128 字符。');
  await applyToCurrentView('/v1/query/preview',{dataset_id:dataset,record_ids:ids,query,
    lookup_mode:mode,document_kind:$('cpu-document-kind').value,tantivy_recall:mode==='text'&&$('cpu-preview-tantivy').checked,
    bm25s_recall:mode==='text'&&$('cpu-preview-bm25s').checked,
    evidence_budget:packBudget.value?Number(packBudget.value):2048,
    fuzzy_lookup:mode!=='text'&&$('cpu-lookup-fuzzy').checked,
    include_context:$('cpu-preview-context').checked,
    contextual_index:mode==='text'&&$('cpu-contextual').checked,
    query_aliases:mode==='text'?aliases:[],
    suppress_overlap:$('cpu-suppress-overlap').checked,
    ...(perRecord.value?{max_per_record:Number(perRecord.value)}:{})},data=>{
    if(mode!==$('cpu-lookup-mode').value||dataset!==discovery.dataset||ids.some(id=>!discovery.selected.has(id))||ids.length!==discovery.selected.size)
      throw new Error('记录选择已变化，请重新查询。');
    const summary=document.createElement('p');
    summary.textContent=`已检查 ${data.selected_records} 条记录中的 ${data.searched_chunks} 个片段 · 命中 ${data.hits.length} 个。`;
    output.append(summary);
    const receipt=data.retrieval_receipt;
    if(receipt){
      const details=document.createElement('details'), title=document.createElement('summary'), metadata=document.createElement('pre');
      title.textContent=`检索回执 · ${receipt.elapsed_ms} ms`;
      metadata.textContent=JSON.stringify({...receipt,engine_receipts:data.engine_receipts},null,2);details.append(title,metadata);output.append(details);
    }
    if(data.evidence_pack?.spans?.length){
      const pack=data.evidence_pack, panel=document.createElement('details'), title=document.createElement('summary');
      title.textContent=`证据包 · ${pack.spans.length} 个引用 · ${pack.excerpt_bytes} 字节`;
      const entries=document.createElement('ol');
      for(const span of pack.spans){
        const entry=document.createElement('li'), excerpt=document.createElement('pre');
        excerpt.textContent=span.excerpt;entry.append(document.createTextNode(span.citation.record_id),excerpt);
        entries.append(entry);
      }
      const descriptor={dataset_id:dataset,record_ids:Object.keys(pack.source_groups),pack};
      output.append(button('核验本次证据',async()=>{
        const ticket=viewTicket();
        const result=await api('/v1/query/verify-evidence-pack',descriptor);checkView(ticket);
        note('pack-verification',verificationMessage(result));
        $('evidence-verify').scrollIntoView({block:'center'});
      }));
      panel.append(title,entries,
        button('下载证据 JSON',async()=>downloadText('newera-evidence-pack.json',JSON.stringify(descriptor,null,2),'application/json')),
        button('下载证据 Markdown',async()=>{
          const plain=value=>String(value||'').replace(/[\r\n]/g,' ');
          const lines=pack.spans.flatMap(span=>{
            const fence='~'.repeat(Math.max(3,...(span.excerpt.match(/~+/g)||[]).map(run=>run.length+1)));
            return [
              `## ${plain(span.citation.record_id)}`,
              `${plain(span.citation.source_url)} · ${plain(span.citation.upstream_revision)} · ${span.start_char}–${span.end_char}`,
              plain(sourceLabel(span.citation.document_source)),`SHA-256 ${span.excerpt_sha256}`, '', fence, span.excerpt, fence, '',
            ];
          });
          downloadText('newera-evidence-pack.md',['# NewEra evidence',pack.pack_sha256,'',...lines].join('\n'),'text/markdown');
        }));
      output.append(panel);
    }
    for(const hit of data.hits){
      const card=document.createElement('article');card.className='hit';
      const title=document.createElement('strong');title.textContent=hit.citation.record_id||hit.record_stable_id;
      const source=document.createElement('p');source.className='meta';
      source.textContent=`${sourceLabel(hit.citation.document_source)} ${hit.citation.document_source?'· ':''}字符 ${hit.start_char}–${hit.end_char} · ${Object.keys(hit.branch_ranks).join(' + ')} · ${hit.content_sha256}`;
      if(hit.lookup){
        const labels={path_exact:'路径命中',path_similar:'相似路径',definition:'解析器确认定义',mention:'文本提及'};
        const info=document.createElement('p');info.className='meta';
        info.textContent=`${labels[hit.lookup.kind]} · ${hit.lookup.name}`+
          (hit.lookup.similarity<100?` · 名称相似度 ${hit.lookup.similarity}%`:'');
        card.append(info);
      }
      const text=document.createElement('pre');text.textContent=hit.content;
      card.append(title,source,text,button('复制来源引用',async()=>{
        const citation=hit.citation;
        const citationText=[citation.record_id,citation.source_url,citation.upstream_revision,
          `字符 ${hit.start_char}–${hit.end_char}`,`SHA-256 ${hit.content_sha256}`].filter(Boolean).join(' · ');
        await navigator.clipboard.writeText(citationText);
        note('message','已复制来源引用。');
      }));
      const provenance=hit.citation.document_source;
      if(provenance?.method==='tesseract'&&provenance.bbox){
        const location=document.createElement('p');location.className='meta';
        const bounds=provenance.bbox.map(value=>(100*value).toFixed(1)+'%');
        location.textContent='OCR 区域（左、上、右、下） '+bounds.join(' / ')+' · 引文为识别文本';
        card.append(location);
      }
      if(provenance?.table){
        const details=document.createElement('div');
        card.append(button('查看表格与引用单元格',async()=>{
          const ticket=viewTicket();
          const reference={dataset_id:dataset,record_id:hit.record_stable_id};
          const result=await api('/v1/query/table',{...reference,record_ids:ids});
          checkView(ticket);if(!card.isConnected)return;
          drawCellTable(details,result,reference,query,{scope:ids,selections:new Map()});
        }),details);
      }
      if(hit.context?.length){
        const context=document.createElement('details'), label=document.createElement('summary');
        label.textContent='查看相邻片段';context.append(label);
        for(const part of hit.context){
          const meta=document.createElement('p'), excerpt=document.createElement('pre');
          meta.textContent=`字符 ${part.start_char}–${part.end_char}`;excerpt.textContent=part.content;
          context.append(meta,excerpt);
        }
        card.append(context);
      }
      output.append(card);
    }
  });
}));
$('verify-pack').addEventListener('click',event=>action(event.currentTarget,async()=>{
  const file=$('pack-file').files[0];
  if(!file||file.size>128*1024)throw new Error('请选择不超过 128 KiB 的证据 JSON。');
  const ticket=viewTicket();$('pack-verification').textContent='';
  const payload=JSON.parse(await file.text());checkView(ticket);
  const result=await api('/v1/query/verify-evidence-pack',payload);checkView(ticket);
  note('pack-verification',verificationMessage(result));
}));
$('cpu-lab-run').addEventListener('click',event=>action(event.currentTarget,async()=>{
  const dataset=discovery.dataset, selected=[...discovery.selected];
  if(!dataset||!selected.length||dataset!==$('dataset').value.trim())throw new Error('请先选择授权记录。');
  const engines=['sqlite','tantivy','bm25s'].filter(engine=>$('lab-'+engine).checked);
  if(!engines.length)throw new Error('请至少选择一个引擎。');
  const input=$('cpu-lab-cases').value.trim();
  let cases;
  if(input.startsWith('['))cases=JSON.parse(input);
  else cases=(input||$('cpu-preview-query').value).split(/\r?\n/).map(line=>line.trim()).filter(Boolean).map(query=>({query}));
  if(!Array.isArray(cases)||!cases.length||cases.length>8)throw new Error('输入 1–8 条问题，或导入带标注的 JSON 数组。');
  const k=$('cpu-lab-k');
  if(!k.value||!k.checkValidity())throw new Error('K 应为 1 到 25。');
  const output=$('cpu-lab-results');output.replaceChildren();
  await applyToCurrentView('/v1/query/cpu-lab',{dataset_id:dataset,record_ids:selected,engines,cases,cutoff:Number(k.value)},report=>{
    if(dataset!==discovery.dataset||selected.length!==discovery.selected.size||selected.some(id=>!discovery.selected.has(id)))
      throw new Error('记录选择已变化，请重新运行。');
    const summary=document.createElement('p');
    summary.textContent=`${report.cases.length} 条问题 · 已标注 ${report.judged_questions} 条 · ${report.searched_chunks} 个片段`;
    const table=document.createElement('table'), head=table.insertRow();
    for(const name of ['引擎','建索引次数','耗时 ms','nDCG','标注覆盖率']){
      const th=document.createElement('th');th.scope='col';th.textContent=name;head.append(th);
    }
    for(const [engine,receipt] of Object.entries(report.engines)){
      const row=table.insertRow(), scores=report.aggregate[engine];
      for(const value of [engine,receipt.builds,receipt.elapsed_ms,scores.ndcg_at_k?.toFixed(3)??'—',
                            scores.judged_at_k?.toFixed(3)??'—'])row.insertCell().textContent=value;
    }
    const perQuery=document.createElement('details'), heading=document.createElement('summary'), detail=document.createElement('pre');
    heading.textContent='逐题排名';detail.textContent=JSON.stringify(report.cases,null,2);perQuery.append(heading,detail);
    output.append(summary,table,perQuery,button('导出引擎对照 JSON',async()=>{
      downloadText('newera-cpu-lab.json',JSON.stringify(report,null,2),'application/json');
    }));
  });
}));
const researchStatuses={covered:'达到来源要求',partial:'来源不足',no_hits:'无候选证据',
  blocked_dependency:'前置步骤未达标',bridge_not_found:'前置证据中未找到承接词'};
function renderResearch(output, envelope){
  const {plan,report}=envelope, inputs=new Map(plan.steps.map(step=>[step.id,step]));
  const summary=document.createElement('p');summary.textContent=`${report.covered_steps} / ${report.steps.length} 步达到来源要求`;
  const list=document.createElement('ol'), lines=['# NewEra evidence research',report.report_sha256,''];
  for(const step of report.steps){
    const input=inputs.get(step.id), row=document.createElement('li'), title=document.createElement('strong');
    title.textContent=`${step.id} · ${input.query} · ${researchStatuses[step.status]}`;
    const metadata=document.createElement('p');metadata.className='meta';
    metadata.textContent=`来源 ${step.source_count} · 前置步骤 ${step.depends_on.join(', ')||'无'} · 候选 ${step.candidate_ids.length}`;
    row.append(title,metadata);
    lines.push(`## ${step.id}`,`${input.query.replace(/[\r\n]/g,' ')} · ${researchStatuses[step.status]}`,'');
    const evidence=[...step.bridge_evidence,...(step.evidence?.spans||[])];
    for(const span of evidence){
      const card=document.createElement('article');card.className='hit';
      const source=document.createElement('p'), quote=document.createElement('pre');
      source.textContent=`${span.step_id?'前置引文 · ':''}${span.citation.record_id} · 字符 ${span.start_char}–${span.end_char} · ${span.excerpt_sha256}`;
      quote.textContent=span.excerpt;card.append(source,quote);row.append(card);
      const fence='~'.repeat(Math.max(3,...(span.excerpt.match(/~+/g)||[]).map(run=>run.length+1)));
      lines.push(source.textContent.replace(/[\r\n]/g,' '),fence,span.excerpt,fence,'');
    }
    list.append(row);
  }
  output.replaceChildren(summary,list,
    button('下载研究记录 JSON',async()=>downloadText('newera-research.json',JSON.stringify(envelope,null,2),'application/json')),
    button('下载研究证据 Markdown',async()=>downloadText('newera-research.md',lines.join('\n'),'text/markdown')));
}
$('research-run').addEventListener('click',event=>action(event.currentTarget,async()=>{
  const dataset=discovery.dataset, ids=[...discovery.selected];
  if(!dataset||!ids.length||dataset!==$('dataset').value.trim())throw new Error('请先发现并选择研究所需的授权记录。');
  const raw=$('research-steps').value.trim();
  if(!raw)throw new Error('请输入子问题，每行一个，或输入进阶步骤 JSON。');
  const steps=raw.startsWith('[')?JSON.parse(raw):raw.split(/\r?\n/).map(text=>text.trim()).filter(Boolean)
    .map((query,index)=>({id:`step-${index+1}`,query}));
  const budget=$('research-budget');
  if(!budget.value||!budget.checkValidity())throw new Error('证据预算应为 256 到 8192 字节。');
  const output=$('research-results');output.replaceChildren();
  await applyToCurrentView('/v1/query/research',{dataset_id:dataset,record_ids:ids,steps,
    engine:$('research-engine').value, diversity:Number($('research-diversity').value),
    evidence_budget:Number(budget.value)},envelope=>{
    if(dataset!==discovery.dataset||ids.length!==discovery.selected.size||ids.some(id=>!discovery.selected.has(id)))
      throw new Error('记录选择已变化，请重新运行。');
    renderResearch(output,envelope);
  });
}));
$('research-replay').addEventListener('click',event=>action(event.currentTarget,async()=>{
  const file=$('research-file').files[0];
  if(!file||file.size>384*1024)throw new Error('请选择不超过 384 KiB 的研究记录 JSON。');
  const ticket=viewTicket(), saved=JSON.parse(await file.text());checkView(ticket);
  const verdict=await api('/v1/query/research/replay',saved);checkView(ticket);
  const labels={verified:'已核验：方案、范围和证据一致',scope_changed:'授权语料范围已变化',results_changed:'重跑结果已变化'};
  const changes=verdict.changed_steps.length?' · 变动步骤 '+verdict.changed_steps.join(', '):'';
  note('research-verdict',labels[verdict.status]+changes);
}));
$('scope-stage').addEventListener('click',e=>action(e.currentTarget,async()=>{
  if(!discovery.dataset||!discovery.selected.size)throw new Error('请先发现并选择记录。');
  const id=hex();$('scope-run').value=id;note('message','正在构建待核验快照；作业 ID 已保存，可在连接中断后查询。');
  const result=await api('/v1/snapshots',{run_id:id,dataset_id:discovery.dataset,record_ids:[...discovery.selected]});
  show('scope-output',result);note('message',result.state==='succeeded'?'快照已暂存，尚未核验或切换查询范围。':'构建尚未确认，请按作业 ID 查询状态。',result.state!=='succeeded');
}));
$('scope-job-status').addEventListener('click',e=>action(e.currentTarget,async()=>{
  const id=$('scope-run').value.trim();if(!/^[0-9a-f]{32}$/.test(id))throw new Error('请输入快照作业 ID。');
  show('scope-output',await api('/v1/snapshots/status/'+id));note('message','已读取快照作业状态；暂存快照尚需核验，查询范围未改变。');
}));
$('scope-use').addEventListener('click',e=>action(e.currentTarget,async()=>{
  const id=$('scope-run').value.trim();if(!/^[0-9a-f]{32}$/.test(id))throw new Error('请输入快照作业 ID。');
  const checkId=hex();$('scope-check-id').value=checkId;note('message','正在检查快照，检查 ID 已保存，可用于恢复状态。');
  const checked=await api('/v1/snapshots/check',{run_id:id,check_id:checkId});
  if(checked.state!=='succeeded'||checked.check_id!==checkId||checked.run_id!==id||checked.scope_status!=='current_at_check'||typeof checked.snapshot_id!=='string')throw new Error('快照检查未成功，请按检查 ID 查询状态。');
  if(verifyPendingSnapshotBinding(id,checked.snapshot_id).status==='changed')throw new Error('当前快照身份与刷新前记录不同；请重新检查范围并构建新快照。');
  state.snapshot={run_id:id,snapshot_id:checked.snapshot_id};resetForSnapshotChange();
  saveSessionTaskIds();
  note('scope-active',`当前查询：快照作业 ${id}，${checked.record_count} 条记录。查询时会再次核验。`);
  show('scope-output',checked);note('message','已选择该快照用于本页面后续查询；GPU 就绪状态尚未检查。');
}));
$('scope-check-status').addEventListener('click',e=>action(e.currentTarget,async()=>{
  const id=$('scope-check-id').value.trim();if(!/^[0-9a-f]{32}$/.test(id))throw new Error('请输入快照检查 ID。');
  show('scope-output',await api('/v1/snapshots/check-status/'+id));note('message','已查询检查作业；历史结果不会自动选择快照，请重新检查后使用。');
}));
$('index-preflight').addEventListener('click',e=>action(e.currentTarget,async()=>{
  const run=$('scope-run').value.trim();if(!/^[0-9a-f]{32}$/.test(run))throw new Error('请输入快照作业 ID。');
  $('index-batch-plan').replaceChildren();
  const id=hex();$('index-preflight-id').value=id;$('index-preflight-output').textContent='';$('index-preflight-output').classList.add('hidden');$('index-preflight-summary').textContent='';note('message','正在检查索引分块预算，作业 ID 已保存。');
  drawIndexPreflight(await api('/v1/index/preflight',{run_id:run,check_id:id}));
}));
$('index-preflight-status').addEventListener('click',e=>action(e.currentTarget,async()=>{
  $('index-batch-plan').replaceChildren();
  const id=$('index-preflight-id').value.trim();if(!/^[0-9a-f]{32}$/.test(id))throw new Error('请输入预检查作业 ID。');
  drawIndexPreflight(await api('/v1/index/preflight/'+id));
}));
$('index-preflight-id').addEventListener('input',()=>$('index-batch-plan').replaceChildren());
function drawRestoredIndexBatches(plan,epoch){
  if(plan?.schema!=='newera-restored-index-batches-v1'||typeof plan.plan_id!=='string'
     ||!/^urn:newera:index-preflight-batches:[0-9a-f]{64}$/.test(plan.plan_id)||typeof plan.dataset_id!=='string'
     ||!plan.dataset_id||plan.dataset_id.length>512||!Array.isArray(plan.batches)||plan.batches.length>16
     ||!Number.isInteger(plan.skipped_count)||plan.skipped_count<0||plan.skipped_count>16
     ||plan.batches.some((batch,i)=>batch?.batch_index!==i||!['unavailable','current_audit_authorized'].includes(batch.availability)
       ||(batch.availability==='current_audit_authorized'&&(!Array.isArray(batch.record_ids)||batch.record_ids.length<1
          ||batch.record_ids.length>16||batch.record_ids.some(id=>typeof id!=='string'||!id||id.length>512)
          ||!Number.isInteger(batch.chunk_count)||batch.chunk_count<1||batch.chunk_count>1024
          ||!['not_linked','not_current','verified_current'].includes(batch.publication_status)
          ||(batch.publication_status==='verified_current'&&(!/^[0-9a-f]{32}$/.test(batch.publication_run_id)
             ||typeof batch.publication_id!=='string'))))))
    throw new Error('保存的分批计划格式无效。');
  const box=$('index-batch-plan');box.replaceChildren();
  plan.batches.forEach(batch=>{const row=document.createElement('div');
    if(batch.availability==='unavailable'){row.textContent=`第 ${batch.batch_index+1} 批当前不可用。`;box.append(row);return;}
    if(batch.publication_status==='verified_current'){row.textContent=`第 ${batch.batch_index+1} 批已出版并核验（作业 ${batch.publication_run_id}）。`;box.append(row);return;}
    const needsRecovery=batch.publication_status==='not_current';
    if(needsRecovery)row.textContent=`第 ${batch.batch_index+1} 批的已有出版关联当前无法确认。检查作业后可重新暂存、预检并保存新计划；旧关联不会更改。`;
    row.append(button(`${needsRecovery?'重新暂存':'为'}第 ${batch.batch_index+1} 批快照（${batch.record_ids.length} 条，${batch.chunk_count} 块）`,async()=>{
      if(epoch!==authorizationEpoch||$('index-batch-plan-id').value.trim()!==plan.plan_id)throw new Error('计划或授权已变化，请重新恢复。');
      const id=hex();$('scope-run').value=id;note('message','正在为所选批次构建快照；作业 ID 已保存。');
      const result=await api('/v1/snapshots',{run_id:id,dataset_id:plan.dataset_id,record_ids:batch.record_ids});
      if(epoch!==authorizationEpoch||$('index-batch-plan-id').value.trim()!==plan.plan_id||$('scope-run').value.trim()!==id)
        throw new Error('计划、授权或快照作业已变化，请重新查询作业状态。');
      show('scope-output',result);note('message',result.state==='succeeded'?(needsRecovery?'批次快照已暂存，请重新预检并保存新计划，再出版及关联。':'批次快照已暂存，请重新预检后出版。'):'快照尚未确认，请查询作业状态。',result.state!=='succeeded');
    }));box.append(row);});
  note('message',`已恢复 ${plan.batches.length} 批；原预检跳过 ${plan.skipped_count} 条。每批仍须重新预检。`);
}
async function loadBatchPlanCatalog(after){
  const epoch=authorizationEpoch,version=++batchPlanCatalogVersion;
  const page=await api('/v1/index/preflight/plan/catalog',{after,limit:16});
  if(epoch!==authorizationEpoch||version!==batchPlanCatalogVersion)throw new Error('访问状态已变化，请重新查看计划。');
  const valid=id=>typeof id==='string'&&/^urn:newera:index-preflight-batches:[0-9a-f]{64}$/.test(id);
  if(page?.schema!=='newera-index-batch-plan-catalog-v1'||page.contents!=='not_checked'||!Array.isArray(page.plan_ids)
     ||page.plan_ids.length>16||page.plan_ids.some(id=>!valid(id))||!(page.next_after===null||valid(page.next_after)))
    throw new Error('计划目录格式无效。');
  const box=$('index-batch-plan-catalog');box.replaceChildren();
  page.plan_ids.forEach(id=>box.append(button('选择计划 '+id,async()=>{
    if(epoch!==authorizationEpoch||version!==batchPlanCatalogVersion)throw new Error('计划列表已变化，请重新查看。');
    $('index-batch-plan-id').value=id;$('index-batch-plan').replaceChildren();note('message','已选择计划，请恢复并重新核验授权。');
  })));
  batchPlanAfter=page.next_after;$('index-batch-plan-next').disabled=batchPlanAfter===null;
  note('message',page.plan_ids.length?'选择计划后须恢复并重新核验授权。':'此页没有保存的计划。');
}
$('index-batch-plan-list').addEventListener('click',e=>action(e.currentTarget,async()=>{clearBatchPlanCatalog();await loadBatchPlanCatalog(null);}));
$('index-batch-plan-next').addEventListener('click',e=>action(e.currentTarget,async()=>{if(batchPlanAfter!==null)await loadBatchPlanCatalog(batchPlanAfter);}));
$('index-batch-plan-id').addEventListener('input',()=>$('index-batch-plan').replaceChildren());
$('index-batch-plan-save').addEventListener('click',e=>action(e.currentTarget,async()=>{
  const check=$('index-preflight-id').value.trim(),epoch=authorizationEpoch;
  if(!/^[0-9a-f]{32}$/.test(check))throw new Error('请输入预检查作业 ID。');
  const plan=await api('/v1/index/preflight/plan/save',{check_id:check});
  if(epoch!==authorizationEpoch||$('index-preflight-id').value.trim()!==check)throw new Error('预检查已变化，请重新请求。');
  $('index-batch-plan-id').value=plan.plan_id;drawRestoredIndexBatches(plan,epoch);
}));
$('index-batch-plan-restore').addEventListener('click',e=>action(e.currentTarget,async()=>{
  const id=$('index-batch-plan-id').value.trim(),epoch=authorizationEpoch;
  if(!/^urn:newera:index-preflight-batches:[0-9a-f]{64}$/.test(id))throw new Error('请输入有效分批计划 ID。');
  const plan=await api('/v1/index/preflight/plan/restore',{plan_id:id});
  if(epoch!==authorizationEpoch||$('index-batch-plan-id').value.trim()!==id||plan.plan_id!==id)throw new Error('计划或授权已变化，请重新恢复。');
  drawRestoredIndexBatches(plan,epoch);
}));
$('index-batch-plan-link').addEventListener('click',e=>action(e.currentTarget,async()=>{
  const id=$('index-batch-plan-id').value.trim(),run=$('index-publication-id').value.trim(),
    number=$('index-batch-number').value.trim(),epoch=authorizationEpoch;
  if(!/^urn:newera:index-preflight-batches:[0-9a-f]{64}$/.test(id)||!/^[0-9a-f]{32}$/.test(run)
     ||!/^([1-9]|1[0-6])$/.test(number))throw new Error('请输入计划 ID、批次序号和已完成的出版作业 ID。');
  const plan=await api('/v1/index/preflight/plan/link',{plan_id:id,batch_index:Number(number)-1,run_id:run});
  if(epoch!==authorizationEpoch||$('index-batch-plan-id').value.trim()!==id||plan.plan_id!==id)
    throw new Error('计划或授权已变化，请重新恢复。');
  drawRestoredIndexBatches(plan,epoch);
}));
$('index-preflight-plan').addEventListener('click',e=>action(e.currentTarget,async()=>{
  const check=$('index-preflight-id').value.trim(),epoch=authorizationEpoch;
  if(!/^[0-9a-f]{32}$/.test(check))throw new Error('请输入预检查作业 ID。');
  const plan=await api('/v1/index/preflight/plan',{check_id:check});
  if(epoch!==authorizationEpoch||$('index-preflight-id').value.trim()!==check)throw new Error('预检查已变化，请重新规划。');
  if(plan?.schema!=='newera-index-preflight-batches-v1'||plan.check_id!==check||typeof plan.dataset_id!=='string'
     ||!plan.dataset_id||plan.dataset_id.length>512||!Array.isArray(plan.batches)||plan.batches.length>16
     ||!Array.isArray(plan.skipped)||plan.skipped.length>16
     ||plan.skipped.some(item=>!item||typeof item.record_id!=='string'||!item.record_id||item.record_id.length>512
       ||!['unsupported_language','record_validation_failed','chunk_limit_or_empty'].includes(item.status))
     ||plan.batches.some(batch=>!Array.isArray(batch.record_ids)||batch.record_ids.length<1||batch.record_ids.length>16
       ||batch.record_ids.some(id=>typeof id!=='string'||!id||id.length>512)||!Number.isInteger(batch.chunk_count)
       ||batch.chunk_count<1||batch.chunk_count>1024))
    throw new Error('分批计划格式无效。');
  const allIds=[...plan.batches.flatMap(batch=>batch.record_ids),...plan.skipped.map(item=>item.record_id)];
  if(allIds.length>16||new Set(allIds).size!==allIds.length)throw new Error('分批计划记录重复或超出范围。');
  const box=$('index-batch-plan');box.replaceChildren();
  plan.batches.forEach((batch,i)=>{const row=document.createElement('div');
    row.append(button(`为第 ${i+1} 批暂存快照（${batch.record_ids.length} 条，${batch.chunk_count} 块）`,async()=>{
      if(epoch!==authorizationEpoch||$('index-preflight-id').value.trim()!==check)throw new Error('预检查已变化，请重新规划。');
      const id=hex();$('scope-run').value=id;note('message','正在为所选批次构建快照；作业 ID 已保存。');
      const result=await api('/v1/snapshots',{run_id:id,dataset_id:plan.dataset_id,record_ids:batch.record_ids});
      show('scope-output',result);note('message',result.state==='succeeded'?'批次快照已暂存，请重新预检后出版。':'快照尚未确认，请查询作业状态。',result.state!=='succeeded');
    }));box.append(row);});
  plan.skipped.forEach(item=>{const row=document.createElement('p');row.className='muted subtle';
    row.textContent=`跳过 ${item.record_id}：${item.status}`;box.append(row);});
  note('message',`计划 ${plan.batches.length} 批，跳过 ${plan.skipped.length} 条；每批需重新预检和授权。`);
}));
$('index-preflight-history-load').addEventListener('click',e=>action(e.currentTarget,()=>loadPreflightHistory(false)));
$('index-preflight-next').addEventListener('click',e=>action(e.currentTarget,()=>loadPreflightHistory(true)));
$('index-publication').addEventListener('click',e=>action(e.currentTarget,async()=>{
  const snapshot=$('scope-run').value.trim(),preflight=$('index-preflight-id').value.trim();
  if(!/^[0-9a-f]{32}$/.test(snapshot)||!/^[0-9a-f]{32}$/.test(preflight))throw new Error('请先输入已暂存快照和预检查作业 ID。');
  const id=hex();$('index-publication-id').value=id;$('index-publication-output').textContent='';$('index-publication-output').classList.add('hidden');
  note('index-publication-summary','正在出版索引；作业 ID 已保存。');note('message','正在使用受监督 GPU 构建索引。');
  await api('/v1/index/publication',{snapshot_run_id:snapshot,preflight_id:preflight,run_id:id});
  drawIndexPublication(await api('/v1/index/publication/'+id));note('message','已读取索引出版状态。');
}));
$('index-publication-status').addEventListener('click',e=>action(e.currentTarget,async()=>{
  const id=$('index-publication-id').value.trim();if(!/^[0-9a-f]{32}$/.test(id))throw new Error('请输入索引出版作业 ID。');
  drawIndexPublication(await api('/v1/index/publication/'+id));note('message','已读取索引出版状态。');
}));
$('index-publication-snapshot').addEventListener('click',e=>action(e.currentTarget,async()=>{
  const publication=$('index-publication-id').value.trim();
  if(!/^[0-9a-f]{32}$/.test(publication))throw new Error('请输入索引出版作业 ID。');
  const scope=await api('/v1/index/publication/'+publication+'/scope');
  if(scope?.schema!=='newera-published-index-scope-v1'||scope.run_id!==publication||scope.status!=='active_at_check'
      ||typeof scope.dataset_id!=='string'||!Array.isArray(scope.record_ids)||scope.record_ids.length<1||scope.record_ids.length>16
      ||scope.record_ids.some(id=>typeof id!=='string'||!/^urn:newera:record:[0-9a-f]{64}$/.test(id)))
    throw new Error('出版范围格式无效。');
  const id=hex();$('scope-run').value=id;note('message','正在为出版范围构建当前快照；快照作业 ID 已保存。');
  const staged=await api('/v1/snapshots',{run_id:id,dataset_id:scope.dataset_id,record_ids:scope.record_ids});
  show('scope-output',staged);
  note('message',staged.state==='succeeded'?'快照已暂存；请检查并使用后再查询。':'快照未确认，请按快照作业 ID 查询状态。',staged.state!=='succeeded');
}));
$('index-publication-history-load').addEventListener('click',e=>action(e.currentTarget,()=>loadPublicationHistory(false)));
$('index-publication-next').addEventListener('click',e=>action(e.currentTarget,()=>loadPublicationHistory(true)));
$('scope-default').addEventListener('click',e=>action(e.currentTarget,async()=>{state.snapshot=null;pendingSnapshotBinding=null;resetForSnapshotChange();saveSessionTaskIds();note('scope-active','当前查询：启动时指定的快照。');note('message','已切回启动时的快照；查询时将重新核验。');}));
$('history-load').addEventListener('click',e=>action(e.currentTarget,()=>loadHistory(false)));
$('history-next').addEventListener('click',e=>action(e.currentTarget,()=>loadHistory(true)));
function formQuery(query){
  const path=$('source-path').value.trim(), family=$('source-family').value.trim();
  const definition=$('prefer-definition').checked, consensus=$('prefer-consensus').checked;
  return {query,limit:10,han_path_hint:$('han-path-hint').checked,
    ...($('tantivy-recall').checked?{tantivy_recall:true}:{}),...(path?{source_path:path}:{}),
    ...(family?{source_family:family}:{}),...((definition||consensus)?{max_chunks_per_record:1}:{}),
    ...(definition?{prefer_definition_headers:true}:{}),...(consensus?{prefer_lexical_dense_consensus:true}:{})};
}
$('query-form').addEventListener('submit',event=>{
  event.preventDefault();
  action($('query-button'),async()=>{
    const query=$('query').value.trim();
    if(!query)throw new Error('请输入检索问题。');
    await runQuery(formQuery(query));
  });
});
function pinBaseline(){
  state.baseline={...ref()};clearComparison();
  note('compare-baseline-status','基线已固定：'+state.baseline.publication_id);
}
async function compareCurrent(){
  if(!state.baseline)throw new Error('请先固定一次已发布查询作为基线。');
  const candidate=ref();
  if(state.baseline.publication_id===candidate.publication_id)throw new Error('请先查询或恢复另一份结果。');
  clearComparison();
  await applyToCurrentView('/v1/query/compare',{baseline:state.baseline,candidate},drawComparison);
}
$('compare-pin').addEventListener('click',event=>action(event.currentTarget,pinBaseline));
$('compare-run').addEventListener('click',event=>action(event.currentTarget,compareCurrent));
$('benchmark-run').addEventListener('click',event=>action(event.currentTarget,async()=>{
  const files=[...$('benchmark-files').files], tags=$('benchmark-tags').value.split(/\r?\n/);
  if(!files.length||files.length>12||files.some(file=>file.size>256*1024))
    throw new Error('请选择 1–12 份已导出的标注 JSON。');
  const controls=['benchmark-cutoff','benchmark-min-delta','benchmark-min-coverage'].map(id=>$(id));
  if(controls.some(input=>!input.value||!input.checkValidity()))throw new Error('请检查截止位和阈值。');
  const output=$('benchmark-results');output.replaceChildren();
  const cases=[];
  const epoch=authorizationEpoch;
  for(const [index,file] of files.entries()){
    const report=JSON.parse(await file.text());
    if(report.schema!=='newera-relevance-review-v1'||!report.grades)
      throw new Error('请导入盲评标注与评估 JSON。');
    cases.push({baseline:{request_id:report.baseline_request_id,publication_id:report.baseline_publication_id},
      candidate:{request_id:report.candidate_request_id,publication_id:report.candidate_publication_id},
      grades:report.grades,tag:tags[index]?.trim()||'overall'});
  }
  if(epoch!==authorizationEpoch)throw new Error('授权状态已变化，请重新导入。');
  const [cutoff,min_delta,min_coverage]=controls.map(input=>Number(input.value));
  const report=await api('/v1/query/benchmark',{cases,cutoff,min_delta,min_coverage,
      external_check:$('benchmark-cross-check').checked});
  const summary=document.createElement('p');
  const verdict={pass:'达到阈值',regression:'低于阈值',insufficient_evidence:'评测证据不足'};
  summary.textContent=`${report.case_count} 个问题 · ${verdict[report.gate.verdict]} · nDCG@${report.cutoff}`;
  const table=document.createElement('table');
  const head=table.insertRow();
  for(const name of ['分组','基线','候选','差值','95% 区间']){
    const cell=document.createElement('th');cell.scope='col';cell.textContent=name;head.append(cell);
  }
  const fmt=value=>value==null?'—':value.toFixed(3);
  for(const [tag,metrics] of [['全部问题',report.aggregate],...Object.entries(report.slices)]){
    const row=table.insertRow(), metric=metrics.ndcg_at_k;
    for(const value of [tag,fmt(metric.baseline),fmt(metric.candidate),fmt(metric.delta),
      metric.paired_ci95?.map(fmt).join(' 到 ')||'—'])row.insertCell().textContent=value;
  }
  output.append(summary,table);
  if(report.external_check){
    const check=document.createElement('p');
    check.textContent='ir-measures 复核 '+(report.external_check.agrees?'一致':'存在差异');output.append(check);
  }
  output.append(button('导出基准 JSON',async()=>downloadText('newera-benchmark.json',JSON.stringify(report,null,2),'application/json')),
    ...Object.entries(report.trec).map(([key,text])=>button(`下载套件 TREC ${key}`,async()=>downloadText(`newera-suite-${key}.txt`,text))));
}));
$('compare-tantivy').addEventListener('click',event=>action(event.currentTarget,async()=>{
  const query=$('query').value.trim();
  if(!query)throw new Error('请先在上方填写一个检索问题。');
  const request=formQuery(query);
  await runQuery({...request,tantivy_recall:false});
  pinBaseline();
  await runQuery({...request,tantivy_recall:true});
  await compareCurrent();
}));
$('batch-run').addEventListener('click',event=>action(event.currentTarget,async()=>{
  const queries=[...new Set($('batch-queries').value.split(/\r?\n/).map(line=>line.trim()).filter(Boolean))];
  if(!queries.length||queries.length>6||queries.some(query=>query.length>512))
    throw new Error('请输入 1–6 条不同的问题，每行一条，单条最多 512 字符。');
  const requests=queries.map(formQuery);
  const output=$('batch-output');
  const rows=queries.map(query=>{
    const row=document.createElement('li');
    row.textContent=query+' · 等待';return row;
  });
  output.replaceChildren(...rows);
  for(const [index,request] of requests.entries()){
    const row=rows[index];
    row.textContent=request.query+' · 正在检索';
    try {
      await runQuery(request);
      if(!state.ref)throw new Error('查询尚未发布。');
      const published={...state.ref};
      row.textContent=request.query+' · 已发布';
      row.append(button('打开结果',()=>load(published)));
    } catch(error){
      row.textContent=request.query+' · 已停止';
      const id=$('query-id').value;
      if(/^[0-9a-f]{32}$/.test(id))row.append(document.createTextNode(' · 请求 '+id));
      throw error;
    }
  }
  note('message',`已完成 ${requests.length} 条查询。可以逐条打开已发布结果。`);
}));
$('restore').addEventListener('click',e=>action(e.currentTarget,async()=>{const r={request_id:$('query-id').value.trim(),publication_id:$('publication-id').value.trim()};await load(r);}));
$('status-button').addEventListener('click',e=>action(e.currentTarget,async()=>{const id=$('query-id').value.trim();if(!/^[0-9a-f]{32}$/.test(id))throw new Error('请输入请求 ID。');const result=await api('/v1/query/status/'+id);show('inspect-output',result);if(result.publication_id)$('publication-id').value=result.publication_id;note('message','已查询作业状态；如有发布 ID，可恢复结果。');}));
$('resume-query').addEventListener('click',e=>action(e.currentTarget,async()=>{const id=$('query-id').value.trim();if(!/^[0-9a-f]{32}$/.test(id))throw new Error('请输入请求 ID。');note('message','正在验证未启动请求并继续受监督查询。');const job=await api('/v1/query/resume',{request_id:id});if(job.state==='succeeded'&&job.publication_state==='published'&&typeof job.publication_id==='string'){await load({request_id:id,publication_id:job.publication_id});}else{show('inspect-output',job);note('message','查询尚未得到已发布结果，请按请求 ID 查询状态。',true);}}));
$('dossier').addEventListener('click',e=>action(e.currentTarget,async()=>{await applyToCurrentView('/v1/query/dossier',ref(),result=>{show('inspect-output',result);note('message','来源声明与质量观察需要结合其各自证据解读。');});}));
$('bundle-build').addEventListener('click',e=>action(e.currentTarget,async()=>{
  if(!state.bundleClaims.length)throw new Error('请先从一个或多个检索结果中加入原文claim。');
  let capabilityMetricLinks=[];
  const metricText=$('bundle-metric-links').value.trim();
  if(metricText){try{capabilityMetricLinks=JSON.parse(metricText);}catch{throw new Error('能力—指标映射必须是有效 JSON 数组。');}
    if(!Array.isArray(capabilityMetricLinks)||capabilityMetricLinks.length>50)throw new Error('能力—指标映射必须为最多50项的 JSON 数组。');}
  const result=await applyToCurrentView('/v1/query/evidence-bundle',
    {...ref(),claims:state.bundleClaims,spans:state.bundleSpans,capability_metric_links:capabilityMetricLinks},bundle=>{
      if(bundle?.schema!=='newera-typed-evidence-bundle-v1'||bundle.publication_id!==state.ref?.publication_id
         ||!Array.isArray(bundle.claims)||bundle.claims.length!==state.bundleClaims.length
         ||bundle.claims.some(item=>!['supports','contradicts','unknown'].includes(item.status)
            ||item.claim_text_status!=='not_evaluated'))
        throw new Error('证据包回执格式或发布身份无效。');
      show('bundle-output',bundle);
      note('bundle-count',`证据包状态：${bundle.state}；支持 ${bundle.claim_status_counts.supports}、矛盾 ${bundle.claim_status_counts.contradicts}、未知 ${bundle.claim_status_counts.unknown}。`);
      note('message','状态仅对应结构化证据字段；能力—指标关联由操作者声明，指标制品未打开，语义关系、因果效果和训练授权均未评估。');
    });
  return result;
}));
function readCodeGraphBindings(){
  const lines=$('code-graph-bindings').value.trim().split(/\r?\n/);
  if(!lines.length||lines.length>100)throw new Error('请输入 1–100 条符号映射。');
  const bindings=lines.map(line=>{const parts=line.trim().split(/\s+/),index=Number(parts[0]);
    if(parts.length!==2||!/^\d+$/.test(parts[0])||!Number.isSafeInteger(index)||index<1||index>state.hits.length||parts[1].length>512)
      throw new Error('每行输入结果序号和完整符号名。');
    return {record_id:state.hits[index-1].record_stable_id,symbol:parts[1]};});
  if(new Set(bindings.map(item=>item.symbol)).size!==bindings.length)throw new Error('符号名不能重复。');
  return bindings;
}
$('code-graph-run').addEventListener('click',e=>action(e.currentTarget,async()=>{
  const bindings=readCodeGraphBindings(),graphName=selectedCodeGraphName();
  await applyToCurrentView('/v1/query/code-graph',{...ref(),bindings,graph_name:graphName},result=>{
    show('inspect-output',result);note('message','代码图关系为索引观察；语法证据不证明运行时调用或训练资格。');});
}));
$('code-relation-target-id').addEventListener('input',()=>{$('code-relation-target-symbol').value='';$('code-relation-target-filter').value='';});
$('code-relation-target-filter').addEventListener('input',()=>$('code-relation-target-symbol').value='');
$('code-relation-discover').addEventListener('click',e=>action(e.currentTarget,async()=>{
  const targetId=$('code-relation-target-id').value.trim(), filter=$('code-relation-target-filter').value.trim();
  if(!targetId||targetId.length>512)throw new Error('请输入快照范围内的目标记录 ID。');
  if(filter.length>512)throw new Error('目标定义筛选不能超过 512 字符。');
  $('code-relation-target-symbol').value='';
  await applyToCurrentView('/v1/query/python-fragments',{...ref(),record_id:targetId,allow_scoped_record:true,
    ...(filter?{symbol:filter}:{})},result=>{
    if($('code-relation-target-id').value.trim()!==targetId||$('code-relation-target-filter').value.trim()!==filter)return;
    if(result?.schema!=='newera-scoped-query-python-fragments-v1'||result.fragment?.record_id!==targetId
       ||!Array.isArray(result.qualified_symbol_candidates)||!Array.isArray(result.fragment?.definitions)
       ||result.qualified_symbol_candidates.some(item=>typeof item!=='string'||item.length>512))
      throw new Error('定义候选结果格式无效。');
    show('inspect-output',result);
    const unique=result.qualified_symbol_candidates.length===1&&result.fragment.truncated===false;
    if(unique)$('code-relation-target-symbol').value=result.qualified_symbol_candidates[0];
    note('message',unique?'已填入唯一候选；来源路径和作用域仍需复核。':result.fragment.truncated?'候选已截断；可按名称筛选后重试。':'请从输出中选择完整符号；来源路径和作用域仍需复核。');
  });
}));
$('code-relation-run').addEventListener('click',e=>action(e.currentTarget,async()=>{
  const bindings=readCodeGraphBindings(),targetId=$('code-relation-target-id').value.trim(),
    targetSymbol=$('code-relation-target-symbol').value.trim(),scoped=Boolean(targetId||targetSymbol);
  if(scoped&&(!targetId||!targetSymbol||targetId.length>512||targetSymbol.length>512||bindings.length!==1))
    throw new Error('范围内目标需填写记录 ID 和完整符号，映射框只保留一行来源调用。');
  const target=scoped?{record_id:targetId,symbol:targetSymbol}:bindings[1];
  if((!scoped&&bindings.length!==2)||!target||bindings[0].record_id===target.record_id)
    throw new Error('请输入两条不同记录：第一行来源调用，第二行目标定义。');
  await applyToCurrentView('/v1/query/python-relation',{...ref(),source_record_id:bindings[0].record_id,
    target_record_id:target.record_id,source_symbol:bindings[0].symbol,target_symbol:target.symbol,
    allow_scoped_target:scoped},result=>{
      if(result?.schema!=='newera-scoped-query-python-relation-v1'||result.relation?.runtime_resolution!=='not_evaluated')
        throw new Error('跨记录候选结果格式无效。');
      show('inspect-output',result);note('message','这是语法候选；目标作用域和运行时解析可能未知。');
    });
}));
$('preview').addEventListener('click',e=>action(e.currentTarget,async()=>{await applyToCurrentView('/v1/query/candidates',ref(),result=>{show('candidate-output',result);note('message','这是审查候选，训练资格尚未评估。');});}));
$('publish').addEventListener('click',e=>action(e.currentTarget,async()=>{const id=hex();$('candidate-id').value=id;await applyToCurrentView('/v1/query/candidates/publish',{...ref(),candidate_id:id},result=>{if(!result.receipt_id)throw new Error('发布尚未生成收据，请检查服务状态。');$('candidate-receipt').value=result.receipt_id;state.candidate={candidate_id:id,receipt_id:result.receipt_id};show('candidate-output',result);note('message','发布状态：'+String(result.state)+'；训练资格尚未评估。',result.state!=='published');});}));
function candidateRef(){return {candidate_id:$('candidate-id').value.trim(),receipt_id:$('candidate-receipt').value.trim()};}
$('candidate-status').addEventListener('click',e=>action(e.currentTarget,async()=>{await applyToCurrentView('/v1/candidates/status',candidateRef(),result=>{show('candidate-output',result);note('message','已按当前授权重查候选收据。');});}));
$('candidate-read').addEventListener('click',e=>action(e.currentTarget,async()=>{await applyToCurrentView('/v1/candidates/read',candidateRef(),result=>{show('candidate-output',result);note('message','已重查候选清单；训练资格尚未评估。');});}));
$('candidate-training-preflight').addEventListener('click',e=>action(e.currentTarget,async()=>{
  const route_id=$('candidate-training-route').value;
  await applyToCurrentView('/v1/candidates/training-preflight',{...candidateRef(),route_id},result=>{
    if(result?.schema!=='newera-candidate-training-route-preflight-v1'||!Array.isArray(result.dataset_checks)
        ||result.training_eligibility!=='not_evaluated'||result.training_started!==false
        ||typeof result.next_action!=='string')throw new Error('训练路由预检结果格式无效。');
    show('candidate-output',result);note('message',result.next_action,result.status!=='route_ready');
  });
}));
async function loadCatalogBackups(){
  const data=await api('/v1/catalog/backups'),box=$('catalog-backups');box.replaceChildren();
  if(data?.schema!=='newera-catalog-backup-list-v1'||!Array.isArray(data.backups))throw new Error('备份列表格式无效。');
  if(!data.backups.length){const empty=document.createElement('p');empty.className='muted subtle';empty.textContent='尚无可用备份。';box.append(empty);return;}
  for(const item of data.backups){const row=document.createElement('div');row.className='history-item';
    const details=document.createElement('span');details.textContent=`${item.backup_id} · generation ${item.generation} · ${item.bytes} bytes · ${item.manifest_sha256}`;row.append(details);
    row.append(button('隔离恢复',async()=>{const run_id=hex();$('catalog-job-id').value=run_id;$('catalog-quarantine-id').value='quarantine-'+run_id;
      state.catalogBackup={backup_id:item.backup_id,manifest_sha256:item.manifest_sha256};
      const result=await api('/v1/catalog/restore',{backup_id:item.backup_id,run_id,manifest_sha256:item.manifest_sha256});
      show('catalog-output',result);note('message','恢复结果仍处于隔离状态，未激活。');}));
    row.append(button('选择用于比较',async()=>{state.catalogBackup={backup_id:item.backup_id,manifest_sha256:item.manifest_sha256};
      note('message','已选择备份锚点；输入已有隔离目录 ID 后可重新比较。');}));box.append(row);
  }
}
$('catalog-backup-list').addEventListener('click',e=>action(e.currentTarget,async()=>{await loadCatalogBackups();note('message','已读取本机备份清单；授权状态不由备份清单推断。');}));
$('catalog-backup-create').addEventListener('click',e=>action(e.currentTarget,async()=>{const run_id=hex();$('catalog-job-id').value=run_id;
  const result=await api('/v1/catalog/backup',{run_id});show('catalog-output',result);
  if(result.state==='succeeded')await loadCatalogBackups();note('message','备份作业已返回状态；请核对清单和收据。',result.state!=='succeeded');}));
$('catalog-job-status').addEventListener('click',e=>action(e.currentTarget,async()=>{const run_id=$('catalog-job-id').value.trim();
  if(!/^[0-9a-f]{32}$/.test(run_id))throw new Error('请输入有效的目录作业 ID。');
  const result=await api('/v1/catalog/jobs/'+run_id);show('catalog-output',result);note('message','已读取作业状态；未知状态不会自动重跑。');}));
$('catalog-compare').addEventListener('click',e=>action(e.currentTarget,async()=>{const quarantine_id=$('catalog-quarantine-id').value.trim();
  const selected=state.catalogBackup;
  if(!selected||!/^backup-[0-9a-f]{32}$/.test(selected.backup_id)||!/^[0-9a-f]{64}$/.test(selected.manifest_sha256)||!/^quarantine-[0-9a-f]{32}$/.test(quarantine_id))
    throw new Error('恢复回执缺少可核验的备份锚点或隔离目录。');
  const result=await api('/v1/catalog/restore/compare',{backup_id:selected.backup_id,quarantine_id,manifest_sha256:selected.manifest_sha256});show('catalog-output',result);
  note('message','已比较隔离目录；系统仍未激活恢复数据。');}));
"""

MARKUP = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>NewEra · 训练数据审查</title><style>__STYLE__</style></head><body>
<header><div class="wrap"><div><h1>NewEra / 训练数据审查</h1><p class="on-dark subtle">检索、核验证据并整理候选</p></div><span class="badge">本机 · 审查用途</span></div></header>
<main><section class="card journey" aria-labelledby="journey-title"><h2 id="journey-title">从本地资料到可核验的证据</h2><p class="muted subtle">选资料、核对页和表、检索原文，再保存可复核的引用。混合索引、多步研究和评测按需展开。</p><details class="journey-bootstrap"><summary>首次使用：初始化本机运行目录</summary><p class="muted subtle">工作区模式先执行：</p><pre>newera-governance --workspace /path/to/newera init</pre><p class="muted subtle">安装模式先配置运行时 registry 与 deny-by-default access policy，再执行 <code>newera-governance init</code>。初始化只验证配置并创建私有数据、模型缓存和制品目录；不会创建数据授权或训练资格，也不会复制数据集或模型。</p></details><nav class="journey-links" aria-label="文档证据工作流">
<a href="#connect-service">1. 连接服务</a><a href="#local-docs">2. 接入并预审资料</a>
<a href="#evidence-search">3. 检索原文</a><a href="#evidence-verify">4. 核验并复用</a>
</nav><div class="row subtle"><a href="#research-branch">多步研究与引擎评测</a>
<a href="#import-sources">来源与混合索引</a><a href="#candidate-workflow">候选与训练预检</a></div></section><aside class="stack"><section id="connect-service" class="card"><h2>连接服务</h2><p class="muted subtle">令牌仅保留在当前页面，不写入浏览器存储。</p><label class="field" for="token">访问令牌</label><input id="token" type="password" autocomplete="off" spellcheck="false"><div class="row"><button id="connect" type="button">连接</button><button id="ready-check" type="button" class="secondary">检查作业准入</button><button id="clear-session-ids" type="button" class="secondary">清除恢复标识</button></div><p id="session-resume-status" class="muted subtle" role="status" aria-live="polite">刷新恢复保存数据集、快照身份及作业/收据标识；快照需重新核验，不保存令牌、查询文本或返回内容。</p><div id="ready-results" aria-live="polite"></div></section>
<section id="local-docs" class="card evidence-step"><h2>接入本地资料</h2>
<p class="muted">选取资料、预审变更，再写入审查目录。写入后可立即用 CPU 检索。</p>
<button id="upload-collections" type="button" class="secondary">加载授权资料集</button>
<label class="field" for="upload-collection">本地资料集</label><select id="upload-collection"></select>
<label class="field" for="upload-files">文档或源码（PDF 需安装扩展）</label>
<input id="upload-files" type="file" accept=".md,.txt,.rst,.py,.rs,.cpp,.js,.ts,.pdf" multiple>
<details><summary>PDF 提取设置</summary>
<label class="field"><input id="upload-tables" type="checkbox" disabled> 提取数字 PDF 的有线表格</label>
<label class="field"><input id="upload-scan-tables" type="checkbox" disabled> 恢复扫描页的完整网格（需选择 OCR 语言）</label>
<label class="field"><input id="upload-advanced-tables" type="checkbox" disabled> 尝试纠偏、合并格与无边框结构（请复核候选）</label>
<fieldset><legend>为无文本层的页启用 OCR（最多三种语言）</legend><div id="upload-ocr"></div></fieldset>
<p id="upload-extract-state" class="muted subtle">加载授权资料集后检查可用的 PDF 工具。</p></details>
<details><summary>撤回现有资料</summary>
<label class="field" for="upload-withdraw">每行填写一个已接入的原文件名</label><textarea id="upload-withdraw"></textarea></details>
<div class="row"><button type="button" id="upload-review" class="secondary">预审变更</button>
<button type="button" id="upload-apply" disabled>确认写入</button>
<button type="button" id="upload-open" class="secondary" hidden>检索本批资料</button>
<button type="button" id="upload-receipt" class="secondary" hidden>下载收据</button></div>
<p id="upload-status" class="status" role="status"></p><ul id="upload-plan"></ul></section>
<section class="card"><h2>目录备份与隔离恢复</h2><p class="muted subtle">备份仅包含治理目录；源数据、索引模型和模型权重需分别备份。恢复先写入隔离目录，当前授权会重放核验，不会自动激活。中断或刷新后重新列出备份、选择“用于比较”的锚点，再填入隔离目录 ID。</p><div class="row"><button id="catalog-backup-list" type="button" class="secondary">列出备份</button><button id="catalog-backup-create" type="button">创建目录备份</button></div><div id="catalog-backups" class="subtle"></div><label class="field" for="catalog-job-id">目录作业 ID</label><div class="row"><input id="catalog-job-id" autocomplete="off"><button id="catalog-job-status" type="button" class="secondary">查询作业</button></div><label class="field" for="catalog-quarantine-id">隔离目录 ID</label><input id="catalog-quarantine-id" autocomplete="off"><button id="catalog-compare" type="button" class="secondary">比较隔离目录</button><pre id="catalog-output" class="hidden out"></pre></section>
<section id="import-sources" class="card"><h2>检索范围</h2><p class="muted subtle">选择资料记录，或展开管理混合索引。</p><label class="field" for="dataset">数据集 ID</label><input id="dataset" value="nlp_code_engineering_pilot_v5"><label class="field" for="scope-family">来源家族（精确匹配，可选）</label><input id="scope-family" maxlength="128" placeholder="例如 pytorch/pytorch"><label class="field" for="scope-language">语言（精确匹配，可选）</label><input id="scope-language" maxlength="128" placeholder="例如 python"><label class="field" for="scope-mode">范围模式</label><select id="scope-mode"><option value="active">已索引记录</option><option value="new">尚未建索引的记录</option><option value="all">所有已授权记录</option></select><p class="muted subtle">未建索引范围每次最多选择 16 条；构建前仍须检查语言和分块预算。</p><div class="row"><button id="discover" type="button" class="secondary">发现记录</button><button id="scope-next" type="button" class="secondary" disabled>下一页</button></div><p id="scope-status" class="muted subtle" role="status"></p><div id="scope-results" tabindex="-1" class="subtle"></div><p id="scope-selection" class="muted subtle">已选择 0 条记录。</p><details><summary>来源接入、覆盖范围与混合索引</summary><div class="row"><button id="import-source-check" type="button" class="secondary">查看导入来源声明</button><button id="import-source-next" type="button" class="secondary" disabled>来源下一页</button></div><p id="import-source-status" class="muted subtle" role="status"></p><div id="import-source-results" class="subtle"></div><label class="field" for="import-preview-id">预览作业 ID</label><input id="import-preview-id" autocomplete="off"><button id="import-preview-status" type="button" class="secondary">查看预览状态</button><pre id="import-preview-output" class="hidden out"></pre><p class="muted subtle">提交只写入本地审查目录，不授予训练资格。</p><button id="import-commit" type="button">导入已预览记录</button><label class="field" for="import-commit-id">导入作业 ID</label><input id="import-commit-id" autocomplete="off"><div class="row"><button id="import-commit-status" type="button" class="secondary">查看导入状态</button><button id="import-commit-resume" type="button" class="secondary">继续未启动导入</button></div><p class="muted subtle">仅对已确认失败或中断且工作进程已退出的导入重放。</p><label class="field" for="import-replay-source">重放前作业 ID</label><input id="import-replay-source" autocomplete="off"><div class="row"><button id="import-replay" type="button" class="secondary">重放当前失败导入</button><button id="import-replay-resume" type="button" class="secondary">继续未启动重放</button></div><pre id="import-commit-output" class="hidden out"></pre><div class="row"><button id="coverage-load" type="button" class="secondary">查看来源覆盖</button><button id="coverage-next" type="button" class="secondary" disabled>覆盖下一页</button></div><p id="coverage-status" class="muted subtle" role="status"></p><div class="row"><button id="coverage-job-start" type="button" class="secondary">扫描全量覆盖</button><button id="coverage-jobs-load" type="button" class="secondary">查看覆盖历史</button><button id="coverage-jobs-next" type="button" class="secondary" disabled>作业下一页</button></div><p id="coverage-jobs-status" class="muted subtle" role="status"></p><div id="coverage-jobs-results" class="subtle"></div><label class="field" for="coverage-job-id">覆盖作业 ID</label><input id="coverage-job-id" autocomplete="off"><button id="coverage-job-check" type="button" class="secondary">查询覆盖作业</button><label class="field" for="coverage-plan-target">每分片目标记录数</label><input id="coverage-plan-target" type="number" min="1" max="102400" value="5000"><div class="row"><button id="coverage-plan-start" type="button" class="secondary">生成分片计划</button><button id="coverage-plan-read" type="button" class="secondary">重查授权并读取计划边界</button></div><p class="muted subtle">计划是历史观察；读取边界时重新检查授权，实际扫描时再次检查。</p><button id="coverage-guided-next" type="button" class="secondary">扫描计划中的下一个分片</button><p id="coverage-guided-status" class="muted subtle" role="status"></p><p class="muted subtle">每次点击扫描一个范围；作业未确认时停止，已完成后填入合并作业 ID。</p><label class="field" for="coverage-id-after">分片下界（不含；留空表示无下界）</label><input id="coverage-id-after" autocomplete="off"><label class="field" for="coverage-id-through">分片上界（含；留空表示无上界）</label><input id="coverage-id-through" autocomplete="off"><button id="coverage-shard-start" type="button" class="secondary">扫描此分片</button><p class="muted subtle">续扫分片时须重新填写原边界；全量续扫请清空两项。</p><label class="field" for="coverage-boundaries">合并边界（递增，每行一个）</label><textarea id="coverage-boundaries" rows="3"></textarea><label class="field" for="coverage-shard-ids">完整分片作业 ID（范围顺序，每行一个）</label><textarea id="coverage-shard-ids" rows="3"></textarea><div class="row"><button id="coverage-candidate-load" type="button" class="secondary">查找历史分片候选</button><button id="coverage-candidate-next" type="button" class="secondary" disabled>候选下一页</button></div><p id="coverage-candidate-status" class="muted subtle" role="status"></p><div id="coverage-candidate-results" class="subtle"></div><p class="muted subtle">候选可能有多个；请按范围顺序选择，每次选择都会验证收据和计划。</p><button id="coverage-guided-restore" type="button" class="secondary">验证并恢复已完成分片</button><p class="muted subtle">刷新后重新读取计划，按范围顺序填入已完成作业 ID，再验证恢复。</p><button id="coverage-merge-start" type="button" class="secondary">复核并合并分片</button><p class="muted subtle">合并将重新授权和重放全部分片；结果不代表训练资格。</p><label class="field" for="coverage-resume-id">待恢复的部分作业 ID</label><input id="coverage-resume-id" autocomplete="off"><button id="coverage-job-resume" type="button" class="secondary">恢复部分扫描</button><p id="coverage-job-status" class="muted subtle" role="status"></p><pre id="coverage-job-output" class="hidden out"></pre><div id="coverage-results" class="subtle"></div><button id="scope-stage" type="button" class="secondary">构建审查快照</button><label class="field" for="scope-run">快照作业 ID</label><input id="scope-run" autocomplete="off"><div class="row"><button id="scope-job-status" type="button" class="secondary">查询快照状态</button><button id="scope-use" type="button" class="secondary">检查并使用</button><button id="scope-default" type="button" class="secondary">切回启动快照</button></div><label class="field" for="scope-check-id">快照检查 ID</label><input id="scope-check-id" autocomplete="off"><button id="scope-check-status" type="button" class="secondary">查询检查状态</button><button id="index-preflight" type="button" class="secondary">检查索引分块预算</button><label class="field" for="index-preflight-id">索引预检查作业 ID</label><input id="index-preflight-id" autocomplete="off"><button id="index-preflight-status" type="button" class="secondary">查询索引预检查状态</button><div class="row"><button id="index-preflight-history-load" type="button" class="secondary">查看近期预检查</button><button id="index-preflight-next" type="button" class="secondary" disabled>预检查下一页</button></div><p id="index-preflight-history-status" class="muted subtle" role="status"></p><div id="index-preflight-history" class="subtle"></div><p id="index-preflight-summary" class="muted subtle" role="status"></p><pre id="index-preflight-output" class="hidden out"></pre><button id="index-preflight-plan" type="button" class="secondary">规划可出版批次</button><button id="index-batch-plan-save" type="button" class="secondary">保存分批计划</button><label class="field" for="index-batch-plan-id">保存的分批计划 ID</label><input id="index-batch-plan-id" autocomplete="off"><button id="index-batch-plan-restore" type="button" class="secondary">恢复分批计划</button><div class="row"><button id="index-batch-plan-list" type="button" class="secondary">查找保存的计划</button><button id="index-batch-plan-next" type="button" class="secondary" disabled>计划下一页</button></div><p class="muted subtle">仅列出本机计划 ID；恢复时重新核验授权。</p><div id="index-batch-plan-catalog" class="subtle"></div><label class="field" for="index-batch-number">已出版批次序号</label><input id="index-batch-number" inputmode="numeric" autocomplete="off"><button id="index-batch-plan-link" type="button" class="secondary">关联出版作业</button><div id="index-batch-plan" class="subtle"></div><p class="muted subtle">出版仅建立审查索引，使用 GPU，需已通过的同一快照预检查。</p><button id="index-publication" type="button">出版审查索引</button><label class="field" for="index-publication-id">索引出版作业 ID</label><input id="index-publication-id" autocomplete="off"><button id="index-publication-status" type="button" class="secondary">查询索引出版状态</button><button id="index-publication-snapshot" type="button" class="secondary">为出版范围构建查询快照</button><div class="row"><button id="index-publication-history-load" type="button" class="secondary">查看近期索引出版</button><button id="index-publication-next" type="button" class="secondary" disabled>出版下一页</button></div><p id="index-publication-history-status" class="muted subtle" role="status"></p><div id="index-publication-history" class="subtle"></div><p id="index-publication-summary" class="muted subtle" role="status"></p><pre id="index-publication-output" class="hidden out"></pre><p id="scope-active" class="muted subtle">当前查询：启动时指定的快照。</p><pre id="scope-output" class="hidden out"></pre></details></section>
<section class="card"><h2>恢复查询</h2><p class="muted subtle">连接中断后，可用请求 ID 查看状态，再用发布 ID 恢复结果。</p><label class="field" for="query-id">请求 ID</label><input id="query-id" autocomplete="off"><label class="field" for="publication-id">发布 ID</label><input id="publication-id" autocomplete="off"><div class="row"><button id="status-button" type="button" class="secondary">查看状态</button><button id="restore" type="button" class="secondary">恢复结果</button><button id="resume-query" type="button" class="secondary">继续未启动查询</button></div><div class="row"><button id="history-load" type="button" class="secondary">查看近期作业</button><button id="history-next" type="button" class="secondary" disabled>下一页</button></div><p id="history-status" class="muted subtle" role="status"></p><div id="history-results"></div></section></aside>
<div class="stack"><section id="evidence-search" class="card evidence-step"><h2>检索原文</h2><p id="evidence-status" class="status" role="status"></p>
<p id="evidence-scope" class="muted subtle">接入资料后可直接检索本批，也可以从来源范围选择记录。</p><label class="field" for="cpu-preview-query">在已勾选的记录中查关键词</label><select id="cpu-lookup-mode" aria-label="速查类型"><option value="text">正文</option><option value="path">文件名或路径</option><option value="symbol">代码符号</option></select><input id="cpu-preview-query" maxlength="512"><label class="field" for="cpu-document-kind">文档范围</label><select id="cpu-document-kind">
<option value="all">所选资料</option><option value="pdf_text">PDF 文本页</option>
<option value="tesseract">扫描识别页</option><option value="table">全部结构化表格</option><option value="scan_grid">扫描表格</option><option value="complex_scan">复杂扫描表格</option><option value="pdfplumber">数字 PDF 表格</option></select><label class="field"><input type="checkbox" id="cpu-lookup-fuzzy" disabled> 使用 RapidFuzz 容错名称匹配</label><label class="field"><input type="checkbox" id="cpu-preview-context"> 附上同一记录的相邻片段</label><label class="field"><input type="checkbox" id="cpu-preview-tantivy"> 使用 Tantivy 补充中文与拼写召回</label><details><summary>召回与去重选项</summary><label class="field"><input id="cpu-contextual" type="checkbox"> 让文件路径和来源家族参与匹配</label><label class="field" for="cpu-aliases">可选查询别名，每行一条，最多三条</label><textarea id="cpu-aliases" maxlength="390"></textarea><label class="field" for="cpu-max-per-record">每条记录最多返回多少片段</label><input id="cpu-max-per-record" type="number" min="1" max="25"><label class="field"><input id="cpu-suppress-overlap" type="checkbox"> 折叠同一记录中高度重叠的片段</label></details><label class="field"><input type="checkbox" id="cpu-preview-bm25s"> 使用 BM25S 补充本地关键词召回</label><label class="field" for="cpu-evidence-budget">可选证据包字节预算</label><input id="cpu-evidence-budget" type="number" min="256" max="8192"><button type="button" id="cpu-preview-run">查找原文</button><div id="cpu-preview-results" aria-live="polite"></div></section>
<section id="evidence-verify" class="card evidence-step"><h2>核验并复用证据</h2>
<p class="muted subtle">可立即核验本次检索的引用，也可导入之前下载的 JSON，重新检查引用和当前授权。</p><label class="field">证据包文件 <input id="pack-file" type="file" accept=".json,application/json"></label><button type="button" id="verify-pack">核对原文和权限</button><p id="pack-verification" aria-live="polite"></p></section>
<section id="research-branch" class="card"><h2>研究与评测</h2><details><summary>多步证据研究</summary><label class="field" for="research-steps">每行一个子问题，或输入包含依赖关系的步骤 JSON</label><textarea id="research-steps" maxlength="16000"></textarea><label class="field" for="research-engine">检索引擎</label><select id="research-engine"><option value="sqlite">SQLite</option><option value="bm25s">BM25S</option><option value="hybrid">SQLite + BM25S</option></select><label class="field" for="research-diversity">多样性强度（可选 Pyversity）</label><input id="research-diversity" type="range" min="0" max="1" step="0.1" value="0"><label class="field" for="research-budget">证据预算（字节）</label><input id="research-budget" type="number" min="256" max="8192" value="2048"><button id="research-run" type="button">运行研究方案</button><div id="research-results" aria-live="polite"></div><label class="field">复核已下载的研究记录 <input type="file" id="research-file" accept=".json"></label><button id="research-replay" type="button">重新核验方案和证据</button><p id="research-verdict" aria-live="polite"></p></details><details><summary>CPU 引擎对照</summary><label class="field" for="cpu-lab-cases">每行一个问题，或带标注的 JSON 数组</label><textarea id="cpu-lab-cases" maxlength="16000"></textarea><label class="field"><input type="checkbox" id="lab-sqlite" checked> SQLite</label><label class="field"><input type="checkbox" id="lab-tantivy"> Tantivy</label><label class="field"><input type="checkbox" id="lab-bm25s"> BM25S</label><label class="field" for="cpu-lab-k">Top K</label><input id="cpu-lab-k" type="number" min="1" max="25" value="5"><button type="button" id="cpu-lab-run">测量已选范围</button><div id="cpu-lab-results" aria-live="polite"></div></details></section>
<section id="query-workflow" class="card"><h2>混合索引与发布</h2><p class="muted">在当前授权快照中查找相关资料，查看来源、逐字证据和返回记录的血缘。</p><form id="query-form"><label class="field" for="query">检索问题</label><textarea id="query" placeholder="例如：查找性能分析器的实现"></textarea><label class="field" for="source-path">可选：限定源文件路径</label><input id="source-path" autocomplete="off" placeholder="例如 src/module/parser.py"><p class="muted subtle">路径条件只会缩小当前授权快照；权限与撤销检查仍会逐条执行。</p><label class="field" for="source-family">可选：限定来源家族</label><input id="source-family" autocomplete="off" maxlength="128" placeholder="例如 pytorch/torchrec"><p class="muted subtle">来源家族必须精确匹配当前授权快照元数据，只会缩小检索范围；无法匹配时不回退到其他来源。</p><label class="field"><input id="tantivy-recall" type="checkbox"> 加强关键词召回（Tantivy，适合中文短词及轻微拼写错误）</label><label class="field"><input id="han-path-hint" type="checkbox"> 尝试拼音路径线索（需要本机 ICU uconv，结果需复核）</label><label class="field"><input id="prefer-definition" type="checkbox"> 每条记录优先查看定义头（每条最多一块，结果需复核）</label><label class="field"><input id="prefer-consensus" type="checkbox"> 优先查看词法和向量均靠前的块（每条最多一块，结果需复核）</label><div class="row"><button id="query-button" type="submit">开始检索</button><button id="dossier" type="button" class="secondary">来源与质量摘要</button></div></form><details><summary>批量检索</summary><label class="field" for="batch-queries">每行一个问题，最多六条。沿用上方检索选项。</label><textarea id="batch-queries" maxlength="3100"></textarea><button id="batch-run" type="button">依次检索</button><ol id="batch-output" aria-live="polite"></ol></details><details><summary>对照两次检索</summary><div class="row"><button id="compare-pin" type="button">将当前结果设为基线</button><button id="compare-run" type="button">与当前结果对比</button><button id="compare-tantivy" type="button">对照原生与 Tantivy</button></div><p id="compare-baseline-status" aria-live="polite"></p><div id="comparison-output" aria-live="polite"></div></details><details><summary>跨查询基准评测</summary><label class="field">盲评标注文件 <input id="benchmark-files" type="file" accept=".json" multiple></label><label class="field" for="benchmark-tags">可选分组标签，按文件顺序每行一条</label><textarea id="benchmark-tags" maxlength="396"></textarea><div class="row"><label>K <input id="benchmark-cutoff" type="number" min="1" max="25" value="5"></label><label>最小 nDCG 增量 <input id="benchmark-min-delta" type="number" min="-1" max="1" step="0.01" value="0"></label><label>最小标注覆盖率 <input id="benchmark-min-coverage" type="number" min="0" max="1" step="0.01" value="0.8"></label></div><label class="field"><input id="benchmark-cross-check" type="checkbox"> 用 ir-measures 交叉校验</label><button id="benchmark-run" type="button">运行评测</button><div id="benchmark-results" aria-live="polite"></div></details><label class="field" for="context-radius">相邻上下文范围</label><select id="context-radius"><option value="1">前后各一块</option><option value="2">前后各两块</option><option value="4">前后各四块</option><option value="8">前后各八块</option><option value="16">前后各十六块</option><option value="32">前后各三十二块</option></select><label class="field"><input id="context-assemble" type="checkbox"> 组装连续原文（存在缺口时不拼接）</label><label class="field" for="context-symbol">可选：检查命中块中的定义符号</label><input id="context-symbol" autocomplete="off" placeholder="例如 BinaryConstraint"><p class="muted subtle">解析片段不代表完整定义或语义支持；超出字节预算时请缩小范围。</p><section class="hit"><h3>多记录证据包</h3><p class="muted subtle">为每条quote填写label，选择结果块文本并添加；未选择文本时取该块开头最多64字符。切换查询、发布或授权会清空草稿；构建时服务端重新核验全部来源。状态仅核验结构化证据字段，描述文字的真实性/语义与训练资格均不评估。</p><label class="field" for="bundle-claim-text">当前claim描述（仅作标签，不会做语义判断）</label><input id="bundle-claim-text" maxlength="8192" autocomplete="off"><label class="field" for="bundle-metric-links">可选：能力—指标关联（JSON 数组；仅作未验证声明）</label><textarea id="bundle-metric-links" placeholder='[{"capability_id":"python_repair","metric_id":"pass_rate","metric_value":0.75,"metric_unit":"fraction","evaluation_artifact_sha256":"<64位SHA-256>","claim_ids":["quote-..."]}]'></textarea><p class="muted subtle">指标制品不会被打开；证据到指标的语义关系及因果效果均未评估。</p><p id="bundle-count" class="status subtle">尚未收集引用。</p><button id="bundle-build" type="button" class="secondary">构建并核验证据包</button><pre id="bundle-output" class="hidden out"></pre></section><p id="message" class="status" role="status" aria-live="polite">输入令牌后连接服务。</p><section id="context-panel" class="hidden" aria-labelledby="context-title"><h3 id="context-title">相邻上下文</h3><p class="muted subtle">相邻块已与存储的原记录切片核对，未参与本次排序；语义相关性和训练资格尚未评估。</p><div id="context-results" class="results"></div></section><label class="field" for="code-graph-name">代码图文件名</label><input id="code-graph-name" value="epsilongraph_code.sqlite" autocomplete="off"><label class="field" for="code-graph-bindings">代码图符号（每行：结果序号 完整符号名）</label><textarea id="code-graph-bindings" placeholder="1 sample.alpha&#10;1 sample.beta"></textarea><button id="code-graph-run" type="button" class="secondary">查看代码图关系</button><button id="code-relation-run" type="button" class="secondary">核验跨记录片段候选</button><p class="muted subtle">候选核验使用两行：第一行来源调用，第二行目标定义；如目标未在结果中但已包含于当前授权快照，可只保留来源行并填写下方目标。</p><label class="field" for="code-relation-target-id">可选：快照范围内目标记录 ID</label><input id="code-relation-target-id" autocomplete="off"><label class="field" for="code-relation-target-filter">可选：按定义名称筛选</label><input id="code-relation-target-filter" autocomplete="off" placeholder="例如 UserMethodVariable"><button id="code-relation-discover" type="button" class="secondary">发现目标定义候选</button><label class="field" for="code-relation-target-symbol">可选：目标完整符号名</label><input id="code-relation-target-symbol" autocomplete="off"><section id="graph-panel" class="hidden" aria-labelledby="graph-title"><h3 id="graph-title">返回证据血缘</h3><p id="graph-summary" class="status subtle"></p><p class="muted subtle">选择节点或关系查看身份与引用；可使用 Tab 和回车键。</p><div id="graph-canvas" class="graph-scroll"></div><pre id="graph-detail" class="hidden out"></pre></section><div id="results" class="results"><div class="empty">检索结果将在这里显示</div></div><pre id="inspect-output" class="hidden out"></pre></section>
<section id="candidate-workflow" class="card"><div class="row"><h2>审查候选清单</h2><span class="pill">训练资格未评估</span></div><p class="muted subtle">候选来自本次结果，需单独完成来源、许可和训练用途判断。</p><div class="row"><button id="preview" type="button" class="secondary">预览候选</button><button id="publish" type="button">发布私有清单</button></div><label class="field" for="candidate-id">候选 ID</label><input id="candidate-id" autocomplete="off"><label class="field" for="candidate-receipt">收据 ID</label><input id="candidate-receipt" autocomplete="off"><div class="row"><button id="candidate-status" type="button" class="secondary">重查状态</button><button id="candidate-read" type="button" class="secondary">读取清单</button></div><label class="field" for="candidate-training-route">训练路由预检</label><select id="candidate-training-route"><option value="causal_pretraining">因果预训练</option><option value="instruction_sft">指令微调</option><option value="defensive_security_sft">防御安全微调</option><option value="structured_generation_training">结构化生成训练</option><option value="neural_task_training">神经任务训练</option><option value="neural_task_development">神经任务开发</option></select><button id="candidate-training-preflight" type="button" class="secondary">核对训练路由</button><p class="muted subtle">只核对当前目录路由；不授予训练资格、不改授权、不启动训练。逐记录资格仍由训练入口复核。</p><pre id="candidate-output" class="hidden out"></pre></section></div></main>
<script>__SCRIPT__</script></body></html>"""


def document() -> tuple[str, str]:
    """Return a static document and CSP pinning its exact inline resources."""
    def digest(value: str) -> str:
        return base64.b64encode(hashlib.sha256(value.encode("utf-8")).digest()).decode("ascii")

    html = MARKUP.replace("__STYLE__", STYLE).replace("__SCRIPT__", SCRIPT)
    csp = (f"default-src 'none'; script-src 'sha256-{digest(SCRIPT)}'; style-src 'sha256-{digest(STYLE)}'; "
           "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
    return html, csp
