const assert=require('node:assert/strict'),fs=require('node:fs'),vm=require('node:vm'),path=require('node:path');
class Node {constructor(text){this.textContent=text;this.children=[];} replaceChildren(){this.children=[];} set innerHTML(v){throw Error('unsafe HTML');}}
const nodes=new Map(),$=id=>{if(!nodes.has(id))nodes.set(id,new Node());return nodes.get(id);};
const el=(tag,text,parent)=>{const node=new Node(text);parent?.children.push(node);return node;};
const pending=[],ctx=vm.createContext({$,el,current:'first',api:()=>new Promise(resolve=>pending.push(resolve))});
vm.runInContext(fs.readFileSync(path.join(__dirname,'../activity.js'),'utf8'),ctx);
(async()=>{
  ctx.renderActivity({status:'needs_review',jobs:[],runs:[{role:'TUTOR',status:'SUCCEEDED',provider:'x',model:'<script>unsafe</script>',fallback_used:true,fallback_reason:'<img onerror=alert(1)>'}],reviews:[]});
  assert.match($('activitySummary').textContent,/needs review/);
  assert.ok($('activityRuns').children[0].textContent.includes('<script>'));
  ctx.renderActivity({status:'failed',jobs:[],runs:[{role:'COURSE_DESIGN',status:'FAILED',provider:'application',model:'graph-policy',error:'<img onerror=alert(1)>'}],reviews:[]});
  assert.equal($('activityRuns').children[0].children[0].textContent,'<img onerror=alert(1)>');
  const old=ctx.refreshActivity('first'); ctx.current='second'; const newer=ctx.refreshActivity('second');
  pending[1]({status:'completed',jobs:[],runs:[]});await newer;
  pending[0]({status:'failed',jobs:[],runs:[]});await old;
  assert.equal($('activitySummary').textContent,'Recent generation completed.');
  console.log('Activity safe-rendering and stale-response checks passed');
})().catch(e=>{console.error(e);process.exitCode=1;});
