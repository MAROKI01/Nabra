import React, {useCallback, useEffect, useRef, useState} from 'react'
import {createRoot} from 'react-dom/client'
import {AudioLines, ArrowRight, ChevronDown, Download, FileUp, Mic, Search, Trash2, LoaderCircle, MessageSquareText, Smile, Meh, Frown, Plus, X} from 'lucide-react'
import '@fontsource-variable/manrope/index.css'
import './style.css'
import {VoiceRecorder} from './components/VoiceRecorder'
import {lastModel, migrateSession, rememberModel, usePersistentSession} from './session'
import type {Row, Impact, SavedRow} from './session'

type Health = {model:string, version:string, weights:Record<string,number>}
const labels = ['positive','neutral','negative']
const faces = [Smile, Meh, Frown]
const examples = ['منتوج زوين بزاف','ma3jebnich','service زوين']

async function request<T>(path:string, body?:object, signal?:AbortSignal):Promise<T> {
  const options:RequestInit = {signal}
  if (body) {
    options.method = 'POST'
    if (body instanceof FormData) options.body = body
    else {
      options.headers = {'Content-Type':'application/json'}
      options.body = JSON.stringify(body)
    }
  }
  let response:Response
  try {
    response = await fetch('/' + path, options)
  } catch {
    throw Error('Cannot reach Nabra. Check the connection and try again.')
  }
  const data = await response.json().catch(() => null)
  if (response.status === 503 && path === 'transcribe')
    throw Error('Audio transcription is unavailable. Type or paste the review instead.')
  if (!response.ok || !data)
    throw Error(typeof data?.detail === 'string' ? data.detail : 'The request failed. Check the input and try again.')
  return data
}

function Model({onHealth}:{onHealth:(health:Health)=>Promise<void>}) {
  const [health,setHealth] = useState<Health>()
  const [failed,setFailed] = useState(false)
  const [attempt,retry] = useState(0)
  useEffect(() => {
    const controller = new AbortController()
    const timer = setTimeout(() => controller.abort(), 10000)
    request<Health>('health',undefined,controller.signal).then(async value=>{await onHealth(value);setHealth(value)}).catch(() => setFailed(true))
      .finally(() => clearTimeout(timer))
    return () => { clearTimeout(timer); controller.abort() }
  },[attempt,onHealth])
  if (failed) return <button onClick={() => {setFailed(false); retry(attempt+1)}}>Model unavailable · Retry</button>
  if (!health) return <span role="status">Checking model…</span>
  return <div className="model" title={health.version}><i/>
    {health.model === 'ensemble'
      ? <span>Active ensemble <b>{Math.round(health.weights.darijabert_v4*100)}% DarijaBERT + {Math.round(health.weights.logistic_v3*100)}% Logistic Regression</b></span>
      : <span>Active baseline <b>MAC + normalized logistic regression</b></span>}
  </div>
}

function Detail({row,onExplained}:{row:SavedRow,onExplained:(id:number,terms:Impact[])=>void}) {
  const terms = row.explanation
  const [error,setError] = useState('')
  const [loading,setLoading] = useState(false)
  const pending = useRef<AbortController>()
  useEffect(() => () => pending.current?.abort(),[])
  async function explain() {
    if (pending.current || terms) return
    const controller = new AbortController()
    pending.current = controller
    setLoading(true)
    setError('')
    try {
      const result = await request<Impact[]>('explain',{text:row.text},controller.signal)
      onExplained(row.id,result)
    } catch (e) {
      setError((e as Error).message)
    } finally {
      pending.current = undefined
      setLoading(false)
    }
  }
  return <details onToggle={e => {if (e.currentTarget.open) explain()}}>
    <summary><span className={'tag '+row.sentiment}>{row.sentiment}</span><span className="review-copy"><bdi>{row.text}</bdi>
      {(row.mixed_sentiment || row.scores[row.sentiment]<0.5) && <small className="review-flags">{[row.mixed_sentiment && 'Mixed opinion',row.scores[row.sentiment]<0.5 && 'Uncertain prediction'].filter(Boolean).join(' · ')}</small>}
    </span><ChevronDown/></summary>
    <div className="detail">
      <div>{labels.map(label => <div className="prob" key={label}>
        <span>{label}</span><div><div className={label} style={{width:row.scores[label]*100+'%'}}/></div>
        {(row.scores[label]*100).toFixed(1)}%
      </div>)}<p>Leading score: {(row.scores[row.sentiment]*100).toFixed(1)}%. {row.scores[row.sentiment]<0.5?'No class has a majority of the model score.':''}</p>
      {row.mixed_sentiment && <p>The two contrasting clauses received opposing sentiment predictions.</p>}</div>
      <div><strong>Word impact</strong><p>Change in the predicted score when each word is removed, in percentage points. The first 60 words are tested.</p>
        {loading && <span role="status"><LoaderCircle className="spin"/> Calculating word impact… Long reviews can take 20 seconds or more.</span>}
        {error && <div role="alert">{error} <button onClick={explain}>Retry</button></div>}
        <div className="wrap">{terms?.map((term,i) => <span className="term" key={i}><bdi>{term.word}</bdi> {term.change<0?'+':''}{(-100*term.change).toFixed(1)} pp</span>)}</div>
      </div>
    </div>
  </details>
}

function IndexPanel({rows,filter,select}:{rows:Row[],filter:string,select:(s:string)=>void}) {
  const counts = labels.map(label => rows.filter(row => row.sentiment===label).length)
  const total = rows.length
  const index = total ? (counts[0]+counts[1]/2)*100/total : 0
  return <section className="index">
    <div className="line"><h2>Satisfaction index</h2><span>{total} review{total===1?'':'s'}</span></div>
    <div className="gauge">
      <svg viewBox="0 0 240 128" aria-hidden="true">
        {Array.from({length:51},(_,i) => <path key={i} d="M15 117h14" transform={`rotate(${i*3.6} 120 117)`} stroke={i<17?'#ff9989':i<34?'#f8d184':'#7be0b7'} strokeWidth="3.8" strokeLinecap="round"/>)}
        {!!total && <circle cx="22" cy="117" r="6" fill="white" stroke="#143c38" strokeWidth="2" transform={`rotate(${index*1.8} 120 117)`}/>}
      </svg>
      <strong>{total?index.toFixed(1):'—'}<small> / 100</small></strong>
    </div>
    <p>Positive 100 · Neutral 50 · Negative 0</p>
    {labels.map((label,i) => {
      const Face = faces[i]
      return <button className={'stat '+label} key={label} aria-pressed={filter===label} disabled={!total} onClick={() => select(filter===label?'all':label)}>
        <Face/>{label}<b>{counts[i]}</b><span>{Math.round(100*counts[i]/(total||1))}%</span>
      </button>
    })}
  </section>
}

function download(rows:Row[]) {
  const lines = rows.map(row => ['"'+row.text.replace(/^(?=\s*[=+@-])/,"'").replaceAll('"','""')+'"',row.sentiment,...labels.map(l=>row.scores[l])].join(','))
  const link = document.createElement('a')
  link.href = URL.createObjectURL(new Blob(['\ufefftext,sentiment,positive,neutral,negative\r\n'+lines.join('\r\n')],{type:'text/csv'}))
  link.download='nabra.csv'
  link.click()
  setTimeout(()=>URL.revokeObjectURL(link.href),1000)
}

function SessionPanel({version,modelReady}:{version:string,modelReady:boolean}) {
  const {session,storageError,update,clear} = usePersistentSession(version)
  const {rows,draft} = session
  const [busy,setBusy] = useState('')
  const [notice,setNotice] = useState('')
  const [error,setError] = useState('')
  const [filter,setFilter] = useState('all')
  const [query,setQuery] = useState('')
  const [recorderKey,setRecorderKey] = useState(0)
  const reviews = draft.split('\n').map(t=>t.trim()).filter(Boolean)
  const visible = rows.filter(r=>(filter==='all'||r.sentiment===filter)&&r.text.toLowerCase().includes(query.toLowerCase()))
  function resetFilters() { setFilter('all'); setQuery('') }
  function edit(value:string) { update(previous=>({...previous,draft:value})); setError(''); setNotice('') }
  async function run(path:string,file?:File) {
    if (!modelReady) return false
    setError('')
    setNotice('')
    if (!file && (reviews.length>500 || reviews.some(t=>Array.from(t).length>2000))) {
      setError('Use up to 500 reviews with at most 2,000 characters per line.')
      return false
    }
    const audio = path==='transcribe'
    if (file && file.size>(audio?10000000:5000000)) {
      setError(audio?'Choose an audio file up to 10 MB.':'Choose a spreadsheet up to 5 MB.')
      return false
    }
    setBusy(audio?'Transcribing audio…':file?'Analyzing file…':`Analyzing ${reviews.length} review${reviews.length===1?'':'s'}…`)
    try {
      const form = new FormData()
      if (file) form.append('file',file)
      if (audio) {
        const {text} = await request<{text:string}>(path,form)
        if (!text) throw Error('No speech detected. Try a clearer clip.')
        update(previous=>({...previous,draft:[previous.draft,text].filter(Boolean).join('\n')}))
        setNotice('Check the transcript before analyzing.')
      } else {
        const result = await request<Row[]>(path,file?form:{reviews})
        update(previous=>{
          const added = result.map((row,i)=>({...row,id:previous.nextId+i}))
          return {...previous,rows:[...added,...previous.rows],
            draft:file||previous.draft!==draft?previous.draft:'',nextId:previous.nextId+added.length}
        })
        resetFilters()
        setNotice(`Analyzed ${result.length} review${result.length===1?'':'s'}.`)
      }
      return true
    } catch (e) {setError((e as Error).message);return false}
    finally {setBusy('')}
  }
  return <>

    <main className="container">
      <h1>Customer sentiment</h1>
      <p className="lead">Analyze Moroccan Darija feedback in Arabic script, Arabizi or a mix of languages.</p>
      <div className="workspace">
        <section className="editor">
          <div className="line"><h2><label htmlFor="input">Add reviews</label></h2><span>{reviews.length} / 500</span></div>
          <textarea id="input" dir="auto" placeholder="Type or paste one review per line…" value={draft} disabled={!!busy} onChange={e=>edit(e.target.value)}/>
          <div className="wrap examples">Try <span className="sr">an example</span>{examples.map(text=><button key={text} disabled={!!busy} onClick={()=>edit([draft,text].filter(Boolean).join('\n'))}><Plus/><bdi>{text}</bdi></button>)}</div>
          <button className="primary" disabled={!!busy||!modelReady||!reviews.length} onClick={()=>run('batch')}>{busy?<><LoaderCircle className="spin"/>{busy}</>:<>Analyze reviews <ArrowRight/></>}</button>
          <div className="wrap files">{['import','transcribe'].map(path=><label key={path}>
            {path==='import'?<><FileUp/>Import CSV or Excel</>:<><Mic/>Upload audio</>}
            <input type="file" disabled={!!busy||!modelReady} accept={path==='import'?'.xlsx,.csv':'audio/*'} onChange={e=>{const file=e.target.files?.[0];if(file)run(path,file);e.target.value=''}}/>
          </label>)}</div>
          <VoiceRecorder key={recorderKey} disabled={!!busy||!modelReady} onTranscribe={file=>run('transcribe',file)}/>
          <p>Use a text or review column (5 MB max). Audio up to 30 seconds.</p>
          <div role="status">{busy?'Large requests can take a minute or more.':notice}</div>
          {error && <div role="alert">{error}<button aria-label="Dismiss error" onClick={()=>setError('')}><X/></button></div>}
        </section>
        <IndexPanel rows={rows} filter={filter} select={setFilter}/>
      </div>
      <section className="results">
        <div className="wrap toolbar"><h2>Reviews <small>{visible.length}</small></h2>
          <label className="search"><Search/><input placeholder="Search reviews" aria-label="Search reviews" value={query} onChange={e=>setQuery(e.target.value)}/></label>
          <select aria-label="Sentiment" value={filter} onChange={e=>setFilter(e.target.value)}>
            <option value="all">All sentiments</option>{labels.map(l=><option value={l} key={l}>{l}</option>)}
          </select>
          <button disabled={!visible.length} onClick={()=>download(visible)}><Download/>Export CSV</button>
          <button disabled={(!rows.length&&!draft)||!!busy} onClick={()=>{clear();resetFilters();setError('');setNotice('Saved session cleared.');setRecorderKey(k=>k+1)}}><Trash2/>Clear session</button>
        </div>
        {visible.length?visible.map(row=><Detail key={row.id} row={row} onExplained={(id,terms)=>update(previous=>({...previous,rows:previous.rows.map(item=>item.id===id&&item.text===row.text?{...item,explanation:terms}:item)}))}/>):<div className="empty"><MessageSquareText/>{rows.length?<><span>No matching reviews.</span><button onClick={resetFilters}>Reset filters</button></>:'Analyze reviews to see scores and word impact here.'}</div>}
        <p className="saved-history">Reviews, explanations and draft are saved in this browser for the active model. Clear session removes this history.</p>
        {storageError && <div role="alert">{storageError}</div>}
      </section>
    </main>
  </>
}
function App() {
  const [health,setHealth] = useState<Health>()
  const [initialModel] = useState(lastModel)
  const version = health?.version || initialModel
  const onHealth = useCallback(async (value:Health)=>{
    await migrateSession(value.version,reviews=>request<Row[]>('batch',{reviews}))
    setHealth(value)
  },[])
  useEffect(()=>{if (health) rememberModel(health.version)},[health])
  return <>
    <header><div className="container line"><div className="brand"><AudioLines/>Nabra <span lang="ar">نبرة</span></div><Model onHealth={onHealth}/></div></header>
    <SessionPanel key={version} version={version} modelReady={!!health}/>
  </>
}
createRoot(document.getElementById('root')!).render(<App/>)
