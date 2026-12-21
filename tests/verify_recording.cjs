/* Test the compiled React recording workflow using a controlled microphone stream.
 * Real speech bytes are submitted to the running Whisper endpoint. This does not
 * require microphone hardware, permission prompts or ambient audio.
 */
const {JSDOM} = require('jsdom')
const {File} = require('node:buffer')
const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')

const frontend = path.join(__dirname, '..', 'frontend', 'dist')
const origin = process.env.NABRA_TEST_URL || 'http://127.0.0.1:8000'
const speech = fs.readFileSync(process.argv[2])
const html = fs.readFileSync(path.join(frontend, 'index.html'), 'utf8')
const {window: w} = new JSDOM(html, {runScripts: 'outside-only', url: origin})
const d = w.document
let denied = false
let autoStop = false
let tracksStopped = 0
let revoked = 0
let requests = 0
w.fetch = (url, options) => {
  if (url === '/transcribe') requests++
  return fetch(origin + url, options)
}
w.Blob = Blob
w.File = File
w.FormData = FormData
w.URL.createObjectURL = () => 'blob:nabra-test'
w.URL.revokeObjectURL = () => { revoked++ }
w.isSecureContext = true
Object.defineProperty(w.navigator, 'mediaDevices', {value: {
  async getUserMedia() {
    if (denied) throw new DOMException('Denied', 'NotAllowedError')
    return {getTracks: () => [{stop: () => { tracksStopped++ }}]}
  }
}})
class Recorder {
  static isTypeSupported(type) { return type.startsWith('audio/webm') }
  constructor(_stream, options) {
    this.mimeType = options.mimeType
    this.state = 'inactive'
  }
  start() { this.state = 'recording' }
  stop() {
    this.state = 'inactive'
    w.setTimeout(() => {
      this.ondataavailable?.({data: new Blob([speech], {type: this.mimeType})})
      this.onstop?.()
    }, 0)
  }
}
w.MediaRecorder = Recorder
const originalTimeout = w.setTimeout.bind(w)
w.setTimeout = (callback, delay, ...args) =>
  originalTimeout(callback, autoStop && delay === 29500 ? 50 : delay, ...args)
w.eval(fs.readFileSync(path.join(frontend, d.querySelector('script').getAttribute('src')), 'utf8'))

function findButton(name) {
  return [...d.querySelectorAll('button')].find(button => button.textContent.trim() === name)
}
async function waitFor(check) {
  for (let i=0; i<500; i++) {
    if (check()) return
    await new Promise(resolve=>setTimeout(resolve, 40))
  }
  throw Error(d.body.textContent.slice(0,1000))
}
async function click(name) {
  await waitFor(()=>findButton(name) && !findButton(name).disabled)
  findButton(name).click()
}

;(async () => {
  await click('Record voice')
  await click('Stop recording')
  await waitFor(()=>d.querySelector('.voice-preview audio')?.getAttribute('src') === 'blob:nabra-test')
  assert.equal(tracksStopped, 1)
  await click('Transcribe recording')
  await waitFor(()=>d.querySelector('#input').value.includes('سلام'))
  assert.match(d.querySelector('#input').value, /عليكم/)
  assert.equal(requests, 1)
  await waitFor(()=>findButton('Added to reviews')?.disabled)
  await click('Analyze reviews')
  await waitFor(()=>d.querySelectorAll('summary').length === 1)
  await click('Discard')
  await waitFor(()=>!d.querySelector('.voice-preview'))
  assert.equal(revoked, 1)

  denied = true
  await click('Record voice')
  await waitFor(()=>d.querySelector('.voice-recorder [role=alert]')?.textContent.includes('permission was denied'))
  assert.equal(tracksStopped, 1)

  denied = false
  autoStop = true
  await click('Record voice')
  await waitFor(()=>d.querySelector('.voice-preview audio'))
  assert.equal(tracksStopped, 2)
  await click('Discard')
  await click('Clear session')
  await waitFor(()=>!d.querySelector('summary'))
  assert.equal(requests, 1)
  console.log('Recorder start/stop, preview, real transcription, prediction, discard, permission denial and auto-stop passed')
  w.close()
})().catch(error => {console.error(error);w.close();process.exitCode=1})
