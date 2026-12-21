import React, {useEffect, useRef, useState} from 'react'
import {Mic, Square, Trash2, LoaderCircle} from 'lucide-react'

type Phase = 'idle' | 'requesting' | 'recording' | 'stopping'
const MAX_SECONDS = 30
const AUTO_STOP_MS = 29500
const MAX_BYTES = 10_000_000

function extension(type:string) {
  if (type.includes('mp4')) return 'm4a'
  if (type.includes('ogg')) return 'ogg'
  if (type.includes('wav')) return 'wav'
  return 'webm'
}

export function VoiceRecorder({disabled,onTranscribe}:{disabled:boolean,onTranscribe:(file:File)=>Promise<boolean>}) {
  const [phase,setPhase] = useState<Phase>('idle')
  const [seconds,setSeconds] = useState(0)
  const [clip,setClip] = useState<File>()
  const [preview,setPreview] = useState('')
  const [error,setError] = useState('')
  const [transcribed,setTranscribed] = useState(false)
  const recorder = useRef<MediaRecorder>()
  const stream = useRef<MediaStream>()
  const interval = useRef<ReturnType<typeof setInterval>>()
  const timeout = useRef<ReturnType<typeof setTimeout>>()
  const mounted = useRef(true)
  const active = useRef(false)

  function release() {
    clearInterval(interval.current)
    clearTimeout(timeout.current)
    stream.current?.getTracks().forEach(track=>track.stop())
    stream.current = undefined
    recorder.current = undefined
    active.current = false
  }

  useEffect(()=>{
    mounted.current = true
    return ()=>{
      mounted.current = false
      const current = recorder.current
      if (current && current.state !== 'inactive') {
        current.onstop = null
        current.ondataavailable = null
        current.onerror = null
        current.stop()
      }
      release()
    }
  },[])

  useEffect(()=>{
    if (!clip) {setPreview('');return}
    const url = URL.createObjectURL(clip)
    setPreview(url)
    return ()=>URL.revokeObjectURL(url)
  },[clip])

  function stop() {
    const current = recorder.current
    if (current?.state === 'recording') {
      setPhase('stopping')
      current.stop()
    }
  }

  async function start() {
    if (active.current || disabled) return
    setError('')
    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
      setError('Microphone recording requires HTTPS or localhost and a supported browser. You can still upload audio.')
      return
    }
    active.current = true
    setPhase('requesting')
    setSeconds(0)
    try {
      const input = await navigator.mediaDevices.getUserMedia({audio:true})
      if (!mounted.current) {input.getTracks().forEach(track=>track.stop());return}
      stream.current = input
      const mimeType = ['audio/webm;codecs=opus','audio/ogg;codecs=opus','audio/mp4']
        .find(type=>MediaRecorder.isTypeSupported(type))
      const current = new MediaRecorder(input,mimeType?{mimeType,audioBitsPerSecond:64000}:undefined)
      const chunks:Blob[] = []
      recorder.current = current
      current.ondataavailable = event => {if (event.data.size) chunks.push(event.data)}
      current.onerror = ()=>{
        current.onstop = null
        release()
        setPhase('idle')
        setError('Recording failed. Check your microphone and try again.')
      }
      current.onstop = ()=>{
        const type = current.mimeType || chunks[0]?.type || 'audio/webm'
        const blob = new Blob(chunks,{type})
        release()
        setPhase('idle')
        if (!blob.size || blob.size>MAX_BYTES) {
          setError('Recording is empty or too large. Try a shorter clip.')
          return
        }
        setClip(new File([blob],'recording.'+extension(type),{type}))
        setTranscribed(false)
      }
      current.start()
      setClip(undefined)
      setTranscribed(false)
      setPhase('recording')
      const began = performance.now()
      interval.current = setInterval(()=>setSeconds(Math.min(MAX_SECONDS,Math.floor((performance.now()-began)/1000))),200)
      timeout.current = setTimeout(stop,AUTO_STOP_MS)
    } catch (reason) {
      release()
      setPhase('idle')
      if (!mounted.current) return
      const name = (reason as Error).name
      setError(name==='NotAllowedError'?'Microphone permission was denied. Allow microphone access or upload audio.':
        name==='NotFoundError'?'No microphone was found. Connect a microphone or upload audio.':
        'Could not open the microphone. Check your device and try again.')
    }
  }

  async function transcribe() {
    if (clip && await onTranscribe(clip)) setTranscribed(true)
  }

  return <div className="voice-recorder">
    <div className="wrap voice-actions">
      {phase==='recording'
        ? <button className="record-stop" onClick={stop}><Square/> Stop recording</button>
        : <button disabled={disabled||phase!=='idle'} onClick={start}>
            {phase==='requesting'||phase==='stopping'?<LoaderCircle className="spin"/>:<Mic/>}
            {phase==='requesting'?'Allow microphone…':phase==='stopping'?'Preparing recording…':'Record voice'}
          </button>}
      <span role="status" className="voice-time">
        {phase==='recording'?<><i/> Recording {seconds}s / {MAX_SECONDS}s</>:clip?'Recording ready to preview':'Up to 30 seconds'}
      </span>
    </div>
    {clip && phase==='idle' && <div className="voice-preview">
      <audio controls src={preview} aria-label="Preview recorded audio"/>
      <div className="wrap">
        <button disabled={disabled||transcribed} onClick={transcribe}>{transcribed?'Added to reviews':'Transcribe recording'}</button>
        <button disabled={disabled} onClick={()=>{setClip(undefined);setTranscribed(false);setError('')}}><Trash2/> Discard</button>
      </div>
    </div>}
    {error && <div role="alert">{error}</div>}
  </div>
}
