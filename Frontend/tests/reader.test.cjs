const assert=require('node:assert/strict'), fs=require('node:fs'), vm=require('node:vm'), path=require('node:path');
class Node {
  constructor(tag,text){ this.tag=tag; this.textContent=text; this.children=[]; this.hidden=false; }
  append(n){this.children.push(n);} replaceChildren(){this.children=[];}
  setAttribute(k,v){this[k]=v;} querySelector(){return null;}
  set innerHTML(v){throw Error('Untrusted content cannot use innerHTML');}
  set href(v){assert.ok(v.startsWith('#')); this.link=v;}
}
const nodes=new Map();
const $=id=>{if(!nodes.has(id))nodes.set(id,new Node(id));return nodes.get(id);};
const el=(tag,text,parent)=>{const n=new Node(tag,text);parent?.append(n);return n;};
const unsafe='<img src=x onerror=alert(1)> [bad](javascript:alert(1))';
const ready={status:'ready',version_id:'v1',version_number:1,estimated_minutes:10,
  sections:[{heading:unsafe,explanation:unsafe,key_points:[unsafe],examples:[unsafe],
    comprehension_check:{question:unsafe,answer:unsafe},source_chunk_ids:['c']}],
  source_refs:[{chunk_id:'c',filename:unsafe,page_number:2,source_version:1,text:unsafe}]};
const pending=[];
const context=vm.createContext({$,el,current:'course',api:url=>new Promise(resolve=>pending.push({url,resolve})),
  action:fn=>fn,notice:()=>{},setTimeout:()=>1,clearTimeout:()=>{},encodeURIComponent});
vm.runInContext(fs.readFileSync(path.join(__dirname,'../reader.js'),'utf8'),context);
const all=n=>[n,...n.children.flatMap(all)];
(async()=>{
  context.renderWrittenLesson(ready);
  assert.ok(all($('writtenLesson')).filter(n=>n.textContent===unsafe).length>=6);
  assert.ok(all($('writtenLesson')).some(n=>n.tag==='details'));
  context.renderWrittenLesson({status:'needs_review',sections:ready.sections});
  assert.equal($('writtenLesson').children.length,0);
  const old=context.loadWrittenLesson('course','old');
  const newer=context.loadWrittenLesson('course','new');
  const summary={ready:1,total:2,busy:false,lessons:[{lesson_id:'new',status:'ready'}]};
  pending[2].resolve(summary); pending[3].resolve({...ready,version_id:'new-version'}); await newer;
  pending[0].resolve(summary); pending[1].resolve({status:'failed'}); await old;
  assert.ok($('readingStatus').textContent.startsWith('Version'));
  assert.ok($('writtenLesson').children.length>0);

  // Rich formatting: code fence, Markdown table, and LaTeX math render safely without innerHTML
  const richContent={
    status:'ready', version_id:'v2', version_number:2, estimated_minutes:12,
    sections:[{
      heading:'Equations, Tables & Code',
      explanation:'Formula $$y = w^T x + b$$ with inline $x_i$ check.\n\n| Metric | Value |\n| --- | --- |\n| RMSE | 0.12 |\n\n```python\ndef mse(a, b):\n    return a - b\n```',
      key_points:['Preserves equations and code cleanly.'],
      examples:['Inline `mse(a, b)` usage.'],
      comprehension_check:{question:'What is $x_i$?', answer:'Input feature.'},
      source_chunk_ids:['c']
    }],
    source_refs:[{chunk_id:'c',filename:'notes.pdf',page_number:1,source_version:1,text:'Formula y = w^T x + b.'}]
  };
  context.renderWrittenLesson(richContent);
  const rendered=all($('writtenLesson'));
  assert.ok(rendered.some(n=>n.tag==='pre' && all(n).some(c=>c.tag==='code' && String(c.textContent).includes('def mse'))));
  assert.ok(rendered.some(n=>n.tag==='table' && all(n).some(c=>c.tag==='td' && c.textContent==='0.12')));
  assert.ok(rendered.some(n=>n.className==='reading-math-block'));
  assert.ok(rendered.some(n=>n.className==='reading-math-inline'));

  const html=fs.readFileSync(path.join(__dirname,'../index.html'),'utf8');
  assert.equal(html.includes('generateWrittenBatch'),false);
  assert.equal(html.includes('generateWrittenLesson'),false);

  context.stopLessonReader();
  console.log('Reader rendering and stale-response checks passed');
})().catch(e=>{console.error(e);process.exitCode=1;});
