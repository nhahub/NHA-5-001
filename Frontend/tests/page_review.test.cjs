// DOM-contract checks without a browser or external dependencies.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
class Node {
  constructor(tag) { this.tag = tag; this.children = []; }
  append(node) { this.children.push(node); }
  replaceChildren() { this.children = []; }
  set innerHTML(_) { throw Error('Source text must never be rendered as HTML'); }
}
const nodes = new Map();
const $ = id => { if (!nodes.has(id)) nodes.set(id, new Node(id)); return nodes.get(id); };
const el = (tag, text, parent) => { const n = new Node(tag); if (text != null) n.textContent = text; parent?.append(n); return n; };
const requests = [];
const context = vm.createContext({$, el, Map, Object, Math, dirty:true,
  action:fn => fn, api:async (...args) => requests.push(args), refresh:async () => {}, notice:() => {}});
const source = fs.readFileSync(path.join(__dirname, '../app.js'), 'utf8');
vm.runInContext(source.slice(source.indexOf('const pageDrafts ='), source.indexOf("$('reprocessPages').onclick")), context);
const page = {id:'p1', source_version:2, correction_version:0, filename:'<script>alert(1)</script>',
  page_number:1, classification:'uncertain', needs_review:true, corrected:false, method:'OCR', confidence:0.2,
  original_text:'<img src=x onerror=alert(1)>', text:'original', quality_flags:{low_ocr_confidence:true}, correction_history:[]};
const result = {total_pages:2, completed_pages:1, needs_review:1, busy:false, can_correct:true, pages:[page]};
const flatten = n => [n, ...n.children.flatMap(flatten)];
(async () => {
  context.renderPages(result, 'course', 'FAILED');
  assert.equal($('pageProgress').value, 1); assert.equal($('pageProgress').max, 2);
  assert.equal($('reprocessPages').disabled, true);
  let tree = flatten($('pagePreviews'));
  assert.ok(tree.some(n => n.textContent === page.original_text));
  let input = tree.find(n => n.tag === 'textarea');
  input.value = 'reviewed text'; input.oninput();
  context.renderPages(result, 'course', 'FAILED');
  tree = flatten($('pagePreviews'));
  assert.equal(tree.find(n => n.tag === 'textarea').value, 'reviewed text');
  await tree.find(n => n.tag === 'button').onclick();
  assert.equal(requests[0][0], '/courses/course/pages/p1');
  assert.equal(JSON.parse(requests[0][1].body).text, 'reviewed text');
  assert.equal(JSON.parse(requests[0][1].body).source_version, 2);
  context.renderPages({...result, can_correct:false, needs_review:0}, 'course', 'APPROVED');
  tree = flatten($('pagePreviews'));
  assert.ok(tree.filter(n => ['textarea','button','input'].includes(n.tag)).every(n => n.disabled));
  assert.equal($('reprocessPages').hidden, true);
  console.log('Page review DOM contracts passed');
})().catch(error => { console.error(error); process.exitCode = 1; });
