import {useEffect, useRef, useState} from 'react'

export type Impact = {word:string, change:number}
export type Row = {text:string, sentiment:string, scores:Record<string,number>, mixed_sentiment?:boolean}
export type SavedRow = Row & {id:number, explanation?:Impact[]}
type Session = {schema:1, rows:SavedRow[], draft:string, nextId:number}

const LAST_MODEL = 'nabra.last-model.v1'
const PREFIX = 'nabra.session.v1.'
const DEFAULT_MODEL = 'week5-darijabert-v4-lr-v3'
const NEGATION_MODEL = DEFAULT_MODEL + '-negation-v1'
const PREPROCESSING_MODEL = NEGATION_MODEL + '-preprocessing-v1'
const CONTEXTUAL_MODEL = PREPROCESSING_MODEL + '-contextual-negation-v1'
const RETAIL_MODEL = CONTEXTUAL_MODEL + '-retail-rules-v1'
const labels = ['positive','neutral','negative']

const emptySession = ():Session => ({schema:1, rows:[], draft:'', nextId:0})
const keyFor = (version:string) => PREFIX + version
const previousVersions = (version:string) => version===RETAIL_MODEL
  ? [CONTEXTUAL_MODEL,PREPROCESSING_MODEL,NEGATION_MODEL,DEFAULT_MODEL] : version===CONTEXTUAL_MODEL
  ? [PREPROCESSING_MODEL,NEGATION_MODEL,DEFAULT_MODEL] : version===PREPROCESSING_MODEL
  ? [NEGATION_MODEL,DEFAULT_MODEL] : version===NEGATION_MODEL ? [DEFAULT_MODEL] : []

export function lastModel() {
  try { return localStorage.getItem(LAST_MODEL) || DEFAULT_MODEL }
  catch { return DEFAULT_MODEL }
}

export function rememberModel(version:string) {
  try { localStorage.setItem(LAST_MODEL,version) }
  catch { /* The session component reports storage failures. */ }
}

function validRow(row:SavedRow) {
  return row && Number.isSafeInteger(row.id) && row.id>=0 &&
    typeof row.text==='string' && labels.includes(row.sentiment) &&
    row.scores && labels.every(label=>Number.isFinite(row.scores[label]) &&
      row.scores[label]>=0 && row.scores[label]<=1) &&
    (row.mixed_sentiment===undefined || typeof row.mixed_sentiment==='boolean') &&
    (row.explanation===undefined || Array.isArray(row.explanation) &&
      row.explanation.every(impact=>impact && typeof impact.word==='string' &&
        Number.isFinite(impact.change)))
}

function restore(raw:string|null):Session {
  if (!raw) return emptySession()
  const value = JSON.parse(raw) as Session
  if (!value || value.schema!==1 || typeof value.draft!=='string' ||
      !Array.isArray(value.rows) || !value.rows.every(validRow) ||
      !Number.isSafeInteger(value.nextId) || value.nextId<0 ||
      new Set(value.rows.map(row=>row.id)).size!==value.rows.length ||
      value.rows.some(row=>row.id>=value.nextId)) {
    throw Error('Invalid saved session')
  }
  return value
}

// Carry the existing review history and draft into the revised inference
// version. Recompute scores and discard stale explanation values.
export async function migrateSession(version:string, analyze:(reviews:string[])=>Promise<Row[]>) {
  const sources = previousVersions(version)
  if (!sources.length) return
  const key = keyFor(version)
  let raw:string|null
  let source:string|undefined
  try {
    if (localStorage.getItem(key)!==null) return
    source = sources.find(candidate=>localStorage.getItem(keyFor(candidate))!==null)
    raw = source ? localStorage.getItem(keyFor(source)) : null
  } catch { return }
  if (!raw || !source) return
  const previous = restore(raw)
  const rows:SavedRow[] = []
  for (let start=0;start<previous.rows.length;start+=500) {
    const chunk = previous.rows.slice(start,start+500)
    const results = await analyze(chunk.map(row=>row.text))
    if (results.length!==chunk.length || results.some((row,i)=>row.text!==chunk[i].text))
      throw Error('Saved reviews could not be refreshed.')
    rows.push(...results.map((row,i)=>({...row,id:chunk[i].id})))
  }
  if (localStorage.getItem(key)===null) {
    if (localStorage.getItem(keyFor(source))!==raw)
      throw Error('Saved reviews changed during refresh. Please retry.')
    localStorage.setItem(key,JSON.stringify({...previous,rows}))
  }
}

function load(version:string) {
  try {
    return {session:restore(localStorage.getItem(keyFor(version))), error:''}
  } catch {
    return {session:emptySession(),error:'Saved history could not be restored. Browser storage may be unavailable.'}
  }
}

export function usePersistentSession(version:string) {
  const [initial] = useState(()=>load(version))
  const [session,setSession] = useState(initial.session)
  const [storageError,setStorageError] = useState(initial.error)
  const current = useRef(session)
  const unsaved = useRef(!!initial.error)
  const key = keyFor(version)

  function update(change:(value:Session)=>Session) {
    let latest = current.current
    // Read the most recent saved state when another tab has updated it, while
    // retaining in-memory operations that could not be saved.
    if (!unsaved.current) {
      try { latest = restore(localStorage.getItem(key)) }
      catch { unsaved.current = true }
    }
    const next = change(latest)
    try {
      localStorage.setItem(key,JSON.stringify(next))
      unsaved.current = false
      setStorageError('')
    } catch {
      unsaved.current = true
      setStorageError('Your latest changes could not be saved. Export your reviews before closing this page.')
    }
    current.current = next
    setSession(next)
  }

  function clear() {
    const next = emptySession()
    try {
      // Remember an explicitly cleared migrated session so legacy history
      // does not automatically reappear on the next reload.
      if (previousVersions(version).some(source=>localStorage.getItem(keyFor(source))!==null))
        localStorage.setItem(key,JSON.stringify(next))
      else localStorage.removeItem(key)
      unsaved.current = false
      setStorageError('')
    } catch {
      unsaved.current = true
      setStorageError('Browser storage could not be cleared. Remove the site data to delete the saved history.')
    }
    current.current = next
    setSession(next)
  }

  useEffect(()=>{
    function sync(event:StorageEvent) {
      if (event.key!==key && event.key!==null) return
      // Protect an in-memory session when storage was full or unavailable.
      if (unsaved.current) return
      try {
        const next = restore(event.key===null ? null : event.newValue)
        current.current = next
        setSession(next)
      } catch {
        unsaved.current = true
        setStorageError('Saved history could not be restored. Export your reviews before closing this page.')
      }
    }
    window.addEventListener('storage',sync)
    return ()=>window.removeEventListener('storage',sync)
  },[key])

  return {session,storageError,update,clear}
}
