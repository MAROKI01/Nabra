/* Exercise real API results and local session persistence using the compiled UI. */
const {JSDOM} = require('jsdom')
const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')

const frontend = path.join(__dirname, '..', 'frontend', 'dist')
const origin = process.env.NABRA_TEST_URL || 'http://127.0.0.1:8000'
const html = fs.readFileSync(path.join(frontend, 'index.html'), 'utf8')
let explanationRequests = 0
let exported

function open(saved = {}, model = 'ensemble') {
  const {window:w} = new JSDOM(html,{runScripts:'outside-only',url:origin})
  for (const [key,value] of Object.entries(saved)) w.localStorage.setItem(key,value)
  w.fetch = (url, options) => {
    if (url === '/explain') explanationRequests++
    if (url === '/health' && model === 'baseline') {
      return Promise.resolve(new Response(JSON.stringify({
        status:'ready',model:'baseline',version:'advanced-mac-normalized',
        weights:{MAC:.5,normalized:.5}
      }),{headers:{'Content-Type':'application/json'}}))
    }
    return fetch(origin+url,options)
  }
  w.Blob=Blob
  w.URL.createObjectURL=blob=>{exported=blob;return 'blob:session-test'}
  w.URL.revokeObjectURL=()=>{}
  w.HTMLAnchorElement.prototype.click=()=>{}
  const d=w.document
  w.eval(fs.readFileSync(path.join(frontend,d.querySelector('script').getAttribute('src')),'utf8'))
  return w
}
async function until(w,test) {
  for (let i=0;i<450;i++) {
    if(test())return
    await new Promise(resolve=>setTimeout(resolve,30))
  }
  throw Error(w.document.body.textContent.slice(0,1200))
}
async function click(w,name) {
  const button=()=>[...w.document.querySelectorAll('button')].find(b=>b.textContent.trim()===name)
  await until(w,()=>button()&&!button().disabled)
  button().click()
}
function snapshot(w) {
  return Object.fromEntries(Array.from({length:w.localStorage.length},(_,i)=>{
    const key=w.localStorage.key(i)
    return [key,w.localStorage.getItem(key)]
  }))
}
const count=w=>w.document.querySelectorAll('summary').length
const draft=w=>w.document.querySelector('#input').value
const legacyKey='nabra.session.v1.week5-darijabert-v4-lr-v3'
const negationKey=legacyKey+'-negation-v1'
const preprocessingKey=negationKey+'-preprocessing-v1'
const contextualKey=preprocessingKey+'-contextual-negation-v1'
const sessionKey=contextualKey+'-retail-rules-v1'

;(async()=>{
  // Existing sessions are refreshed with the revised model without losing
  // review IDs, drafts or the original cache.
  const legacy=JSON.stringify({schema:1,rows:[{id:7,text:'ماخدامش',sentiment:'positive',
    scores:{positive:.516,neutral:.17,negative:.314},explanation:[{word:'ماخدامش',change:.06}]}],
    draft:'unfinished draft',nextId:8})
  const contextual=JSON.stringify({schema:1,rows:[{id:7,text:'المنتج معجبنيش بزاف',sentiment:'positive',
    scores:{positive:.506,neutral:.05,negative:.444},explanation:[{word:'معجبنيش',change:.194}]}],
    draft:'unfinished draft',nextId:8})
  const retail=JSON.stringify({schema:1,rows:[{id:7,text:'جودة رديئة جدا',sentiment:'positive',
    scores:{positive:.6377,neutral:.0786,negative:.2837},explanation:[{word:'رديئة',change:.1}]}],
    draft:'unfinished draft',nextId:8})
  let migrated=open({[legacyKey]:legacy,[negationKey]:legacy,[preprocessingKey]:contextual,[contextualKey]:retail})
  await until(migrated,()=>migrated.document.querySelector('.model') && count(migrated)===1)
  const refreshed=JSON.parse(migrated.localStorage.getItem(sessionKey))
  assert.equal(refreshed.rows[0].sentiment,'negative')
  assert.equal(refreshed.rows[0].text,'جودة رديئة جدا')
  assert.equal(refreshed.rows[0].id,7)
  assert.equal(refreshed.rows[0].explanation,undefined)
  assert.equal(draft(migrated),'unfinished draft')
  assert.equal(migrated.localStorage.getItem(legacyKey),legacy)
  assert.equal(migrated.localStorage.getItem(negationKey),legacy)
  assert.equal(migrated.localStorage.getItem(preprocessingKey),contextual)
  assert.equal(migrated.localStorage.getItem(contextualKey),retail)
  await click(migrated,'Clear session')
  const cleared=snapshot(migrated)
  migrated.close()
  migrated=open(cleared)
  await until(migrated,()=>migrated.document.querySelector('.model'))
  assert.equal(count(migrated),0)
  assert.equal(draft(migrated),'')
  migrated.close()

  let w=open()
  await click(w,'منتوج زوين بزاف')
  await click(w,'ma3jebnich')
  await click(w,'Analyze reviews')
  await until(w,()=>count(w)===2)
  w.document.querySelector('summary').click()
  await until(w,()=>w.document.querySelector('.term'))
  assert.equal(explanationRequests,1)
  await click(w,'service زوين')
  assert.equal(draft(w),'service زوين')
  const saved=snapshot(w)
  assert.equal(JSON.parse(saved[sessionKey]).rows.length,2)
  w.close()

  // Reload and verify cached reviews, explanation, draft and index.
  w=open(saved)
  await until(w,()=>count(w)===2 && w.document.querySelector('.model'))
  assert.equal(draft(w),'service زوين')
  assert.match(w.document.querySelector('.gauge strong').textContent,/50\.0/)
  w.document.querySelector('summary').click()
  await until(w,()=>w.document.querySelector('.term'))
  assert.equal(explanationRequests,1)
  await click(w,'Analyze reviews')
  await until(w,()=>count(w)===3)
  assert.equal(draft(w),'')
  const restored=JSON.parse(w.localStorage.getItem(sessionKey))
  assert.equal(new Set(restored.rows.map(row=>row.id)).size,3)
  await click(w,'Export CSV')
  assert.equal((await exported.text()).split('\r\n').length,4)

  // A different model has its own saved session.
  const combined=snapshot(w)
  w.close()
  w=open(combined,'baseline')
  await until(w,()=>w.document.querySelector('.model')?.textContent.includes('baseline'))
  assert.equal(count(w),0)
  assert.equal(JSON.parse(w.localStorage.getItem(sessionKey)).rows.length,3)
  w.close()

  // Reopen the ensemble and clear only its saved history.
  w=open(combined)
  await until(w,()=>count(w)===3)
  await click(w,'Clear session')
  await until(w,()=>count(w)===0)
  if (w.localStorage.getItem(legacyKey)!==null || w.localStorage.getItem(negationKey)!==null)
    assert.deepEqual(JSON.parse(w.localStorage.getItem(sessionKey)),{schema:1,rows:[],draft:'',nextId:0})
  else assert.equal(w.localStorage.getItem(sessionKey),null)
  const erased=snapshot(w)
  w.close()
  w=open(erased)
  await until(w,()=>w.document.querySelector('.model'))
  assert.equal(count(w),0)
  assert.equal(draft(w),'')
  w.close()

  // Storage quota failures preserve current operations in memory and warn.
  w=open(saved)
  await until(w,()=>count(w)===2 && w.document.querySelector('.model'))
  w.Storage.prototype.setItem=()=>{throw Error('quota')}
  await click(w,'Analyze reviews')
  await until(w,()=>count(w)===3)
  assert.match(w.document.body.textContent,/could not be saved/)
  await click(w,'منتوج زوين بزاف')
  assert.equal(count(w),3)
  assert.equal(draft(w),'منتوج زوين بزاف')
  w.close()
  console.log('Session persistence, cached explanations, draft recovery, export, model isolation, clearing and quota failure passed')
})().catch(error=>{console.error(error);process.exitCode=1})
