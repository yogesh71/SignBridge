import { useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import {
  ArrowUpRight, AudioLines, BookOpen, Camera, Check, ChevronDown, CircleHelp, Clapperboard, Hand,
  LibraryBig, Mic2, Play, ScanLine, Search, Square, Trash2, Undo2, Video, Volume2,
} from 'lucide-react'
import { useStudio, type Info } from './useStudio'
import './style.css'

type View = 'Studio' | 'Dictionary' | 'Model info'
type Entry = { key: string; text: string }
const percent = (value: number, digits = 0) => (100 * value).toFixed(digits) + '%'

function App() {
  const [view, setView] = useState<View>('Studio')
  const [info, setInfo] = useState<Info | null>(null)
  const [apiError, setApiError] = useState('')
  const [query, setQuery] = useState('')
  const [selection, setSelection] = useState<{ event: string; gloss: string } | null>(null)
  const [entries, setEntries] = useState<Entry[]>([])
  const [history, setHistory] = useState<Entry[][]>([])
  const [editing, setEditing] = useState<{ key: string; text: string } | null>(null)
  const [autoSpeech, setAutoSpeech] = useState(false)
  const [announcement, setAnnouncement] = useState('')
  const [speaking, setSpeaking] = useState(false)
  const [speechError, setSpeechError] = useState('')
  const file = useRef<HTMLInputElement>(null)
  const currentUtterance = useRef<SpeechSynthesisUtterance | null>(null)
  const studio = useStudio(info?.handConnections || [])
  const hasSpeech = 'speechSynthesis' in window && 'SpeechSynthesisUtterance' in window

  useEffect(() => {
    const request = new AbortController()
    fetch('/api/info', { signal: request.signal })
      .then(response => {
        if (!response.ok) throw new Error()
        return response.json()
      })
      .then(setInfo)
      .catch(error => {
        if (error.name !== 'AbortError') setApiError('The local model could not be reached. Check the server and reload.')
      })
    return () => request.abort()
  }, [])

  const names = new Map(info?.signs.map(sign => [sign.gloss, sign.name]))
  const displayName = (gloss: string) => names.get(gloss) || gloss
  const result = studio.result
  const choice = result && (selection?.event === result.key ? selection.gloss : result.gloss)
  const choiceText = choice ? displayName(choice) : ''
  const confirmed = result ? entries.find(entry => entry.key === result.key) : undefined
  const currentResult = studio.status.state !== 'Signing' && studio.status.state !== 'Processing' && !studio.status.countdownMs
  const busy = !currentResult

  function speak(text: string) {
    if (!text.trim() || !hasSpeech) return
    setSpeechError('')
    const utterance = new SpeechSynthesisUtterance(text)
    utterance.lang = 'en-US'
    currentUtterance.current = utterance
    const done = () => {
      if (currentUtterance.current !== utterance) return
      currentUtterance.current = null
      setSpeaking(false)
    }
    utterance.onend = done
    utterance.onerror = event => {
      if (currentUtterance.current !== utterance) return
      if (event.error !== 'canceled' && event.error !== 'interrupted') {
        setSpeechError('Speech is unavailable. Check the voices and audio settings in this browser.')
      }
      done()
    }
    window.speechSynthesis.cancel()
    setSpeaking(true)
    window.speechSynthesis.speak(utterance)
  }

  function update(next: Entry[]) {
    setHistory(previous => [...previous.slice(-99), entries])
    setEntries(next)
  }

  function confirm() {
    if (!result || !choice || !currentResult || confirmed?.text === choiceText) return
    const item = { key: result.key, text: choiceText }
    update(confirmed ? entries.map(entry => entry.key === result.key ? item : entry) : [...entries, item])
    setAnnouncement(choiceText + ' confirmed in transcript.')
    if (autoSpeech) speak(choiceText)
  }

  function commitEdit() {
    if (!editing) return
    const text = editing.text.trim()
    if (text && entries.find(entry => entry.key === editing.key)?.text !== text) {
      update(entries.map(entry => entry.key === editing.key ? { ...entry, text } : entry))
      setAnnouncement('Transcript entry updated.')
    }
    setEditing(null)
  }

  function undo() {
    const last = history.at(-1)
    if (!last) return
    setEntries(last)
    setHistory(history.slice(0, -1))
    setEditing(null)
    setAnnouncement('Last transcript change undone.')
  }

  const state = studio.status.countdownMs ? 'Get ready' : studio.status.state
  const replay = studio.source === 'video'
  const manualButton = replay ? (studio.mode === 'manual' ? 'Analyze clip' : 'Play clip')
    : studio.status.countdownMs ? 'Cancel countdown' : studio.status.state === 'Signing' ? 'Recording sign…'
    : studio.status.state === 'Processing' ? 'Analyzing…' : 'Record sign'
  const captureDisabled = studio.connection !== 'Connected' || !studio.status.hasFrame ||
    ['Signing', 'Processing'].includes(studio.status.state) || (replay && studio.clipEnded)
  const connected = studio.connection === 'Connected'
  const statusLabel = studio.connection === 'Offline' && info ? 'Local server ready' : studio.connection
  const signs = info?.signs.filter(sign => (sign.name + ' ' + sign.gloss).toLowerCase().includes(query.trim().toLowerCase())) || []

  return <>
    <a className="skip" href="#content">Skip to content</a>
    <header className="site-header">
      <div className="wrap header-inner">
        <button className="brand" onClick={() => setView('Studio')} aria-label="SignBridge studio">
          <span className="brand-mark"><Hand size={20} strokeWidth={2.25} /></span>
          <span>Sign<span className="brand-bridge">Bridge</span></span>
        </button>
        <nav className="nav" aria-label="Main navigation">
          {([
            ['Studio', ScanLine], ['Dictionary', BookOpen], ['Model info', CircleHelp],
          ] as const).map(([label, Icon]) => <button key={label} onClick={() => setView(label)}
            aria-current={view === label ? 'page' : undefined} className={view === label ? 'nav-active' : ''}>
            <Icon size={16} />{label}
          </button>)}
        </nav>
        <div className="connection" role="status"><span className={connected ? 'status-dot on' : 'status-dot'} />{statusLabel}</div>
      </div>
    </header>

    <main className="wrap" id="content">
      {(apiError || studio.error) && <div className="notice error-notice" role="alert">{studio.error || apiError}</div>}
      <div hidden={view !== 'Studio'}>
      <div className="page-heading">
        <div><h1>Recognition studio</h1><p>Capture an ASL sign, review the prediction, and speak your transcript.</p></div>
        <button className="quiet-link" onClick={() => setView('Dictionary')}><BookOpen size={16} /> Supported signs <ArrowUpRight size={14} /></button>
      </div>
      <div className="workspace">
        <section className="card camera-card" aria-labelledby="camera-title">
          <div className="card-header">
            <div className="heading-with-icon"><span className="small-icon"><Video size={17} /></span><h2 id="camera-title">Camera workspace</h2></div>
            <div className="select-wrap"><Camera size={14} /><select aria-label="Camera device" value={studio.device}
              onChange={event => studio.setDevice(event.target.value)} disabled={!!studio.source || studio.starting}>
              <option value="">Default camera</option>
              {studio.devices.filter(device => device.deviceId).map((device, index) =>
                <option value={device.deviceId} key={device.deviceId}>{device.label || 'Camera ' + (index + 1)}</option>)}
            </select><ChevronDown size={13} /></div>
          </div>
          <div className="camera-content">
            <div className="viewfinder">
              <video ref={studio.video} muted playsInline onEnded={studio.ended} onError={studio.clipProblem}
                aria-label="Camera or clip preview" className={studio.source === 'camera' ? 'mirrored' : ''} />
              <canvas ref={studio.overlay} aria-hidden="true" className={studio.source === 'camera' ? 'mirrored' : ''} />
              {!studio.source && <div className="camera-empty">
                <div className="frame-corners" aria-hidden="true"><i/><i/><i/><i/></div>
                <span className="empty-camera-icon"><Video size={27} strokeWidth={1.6}/></span>
                <strong>{studio.starting ? 'Opening camera…' : 'Camera is off'}</strong>
                <span>Start your camera or replay a local clip.</span>
              </div>}
              <span className="preview-badge"><span className={studio.source ? 'status-dot on' : 'status-dot'} />
                {replay ? 'Clip preview' : studio.source ? 'Camera live' : 'Preview'}</span>
              {studio.status.countdownMs > 0 && <div className="countdown" role="status">Get ready <strong>{Math.ceil(studio.status.countdownMs / 100) / 10}s</strong></div>}
              {studio.status.state === 'Signing' && <div className="countdown recording"><span />{replay ? 'Analyzing clip' : 'Sign now'}</div>}
            </div>
            <div className="camera-toolbar flex flex-wrap items-center gap-2">
              <button className="button primary" onClick={studio.source || studio.starting ? studio.stop : () => void studio.startCamera()}>
                {studio.source || studio.starting ? <Square size={15} /> : <Camera size={17} />}
                {studio.source === 'video' ? 'Close clip' : studio.source ? 'Stop camera' : studio.starting ? 'Cancel' : 'Start camera'}
              </button>
              <button className="button secondary" onClick={() => file.current?.click()}><Clapperboard size={16} /> Replay clip</button>
              <input type="file" accept="video/*" ref={file} className="sr-only" tabIndex={-1}
                aria-label="Choose a local clip" onChange={event => {
                  const selected = event.target.files?.[0]
                  if (selected) studio.loadClip(selected)
                  event.target.value = ''
                }} />
              <label className="switch-label"><input type="checkbox" checked={studio.landmarks}
                onChange={event => studio.toggleLandmarks(event.target.checked)} /><span className="switch" /> Landmarks</label>
            </div>
            {replay && <p className="clip-caption">{studio.clipName}{studio.clipEnded ? ' · Replay complete. Reopen to run again.' : ''}</p>}
          </div>
          <div className="capture-toolbar">
            <div><span className="field-caption">Recognition mode</span><div className="segmented" role="group" aria-label="Recognition mode">
              <button aria-pressed={studio.mode === 'manual'} disabled={busy} onClick={() => studio.selectMode('manual')}>Manual</button>
              <button aria-pressed={studio.mode === 'auto'} disabled={busy} onClick={() => studio.selectMode('auto')}>Automatic</button>
            </div></div>
            <div className="capture-action">
              {(studio.mode === 'manual' || replay) && <button className="button record" disabled={captureDisabled} onClick={() => void studio.capture()}>
                <Play size={15} fill="currentColor" />{manualButton}
              </button>}
              <span>{studio.mode === 'manual' ? replay ? 'Runs from the start to the end of the clip.' : 'One sign per timed capture.' : 'Wait for the result before signing again.'}</span>
            </div>
          </div>
        </section>

        <aside className="side-column">
          <section className="card side-card" aria-labelledby="result-title">
            <div className="side-header"><div className="heading-with-icon"><span className="small-icon"><ScanLine size={17}/></span><h2 id="result-title">Recognition</h2></div>
              <span className={'state-pill ' + state.toLowerCase().replace(' ', '-')} role="status"><span/>{state}</span></div>
            {result && currentResult ? <>
              <div className="result-head"><div><span className="field-caption">Top prediction</span>
                <strong>{result.candidates[0] ? displayName(result.candidates[0].gloss) : 'Uncertain'}</strong></div>
                {result.candidates[0] && <span className="score">{percent(result.candidates[0].score)}</span>}</div>
              {result.reason && <p className="result-reason">{result.reason}</p>}
              {result.candidates.length > 0 && <>
                <div className="candidate-list" role="group" aria-label="Top three predictions">
                  {result.candidates.map((candidate, index) => <button key={candidate.gloss}
                    aria-pressed={choice === candidate.gloss}
                    onClick={() => setSelection({ event: result.key, gloss: candidate.gloss })}>
                    <span>{index + 1}. {displayName(candidate.gloss)}</span><span>{percent(candidate.score)}</span>
                  </button>)}
                </div>
                <button className="button primary confirm" onClick={confirm} disabled={!choice || confirmed?.text === choiceText}>
                  <Check size={16} />{confirmed?.text === choiceText ? 'Confirmed' : confirmed ? 'Replace in transcript' : 'Add to transcript'}
                </button>
              </>}
              <div className="latency" title="Landmark extraction, preprocessing, and model scoring">{Math.round(result.total_ms)} ms processing</div>
            </> : <div className="result-placeholder">
              <div className="result-glyph"><ScanLine size={25} strokeWidth={1.65} /></div>
              <div><strong>{busy ? state : 'No sign captured yet'}</strong>
                <p>{studio.status.state === 'Processing' ? 'Checking the captured sign.' : busy ? 'Keep your hands and shoulders in frame.' : 'Your top predictions will appear here.'}</p></div>
            </div>}
          </section>

          <section className="card side-card transcript-card" aria-labelledby="transcript-title">
            <div className="side-header"><div className="heading-with-icon"><span className="small-icon"><AudioLines size={18}/></span><h2 id="transcript-title">Transcript</h2></div>
              <span className="entry-count">{entries.length} {entries.length === 1 ? 'entry' : 'entries'}</span></div>
            {entries.length === 0 ? <div className="transcript-empty"><Mic2 size={20}/><span>Confirm a prediction to add it here.</span></div>
              : <ol className="entry-list" aria-label="Confirmed transcript">
                {entries.map((entry, index) => <li key={entry.key}>
                  {editing?.key === entry.key
                    ? <input aria-label={'Edit transcript entry ' + (index + 1)} value={editing.text} autoFocus maxLength={80}
                      onChange={event => setEditing({ key: entry.key, text: event.target.value })}
                      onBlur={commitEdit} onKeyDown={event => {
                        if (event.key === 'Enter') commitEdit()
                        else if (event.key === 'Escape') setEditing(null)
                      }} />
                    : <button aria-label={'Edit ' + entry.text} title="Click to edit"
                        onClick={() => setEditing(entry)}>{entry.text}</button>}
                </li>)}
              </ol>}
            <div className="transcript-actions flex flex-wrap items-center gap-2">
              <button className="button primary" disabled={!hasSpeech || (!speaking && !entries.length)} onClick={() => {
                if (speaking) {
                  window.speechSynthesis.cancel()
                  currentUtterance.current = null
                  setSpeaking(false)
                } else speak(entries.map(entry => entry.text).join('. '))
              }}>{speaking ? <Square size={15} /> : <Volume2 size={17} />}{speaking ? 'Stop speech' : 'Speak'}</button>
              <button className="button small secondary" disabled={!history.length} onClick={undo}><Undo2 size={15}/> Undo</button>
              <button className="button small secondary" disabled={!entries.length} onClick={() => {
                update([]); setEditing(null); setAnnouncement('Transcript cleared.')
              }}><Trash2 size={14}/> Clear</button>
            </div>
            <label className="switch-label speech-option"><input type="checkbox" disabled={!hasSpeech} checked={autoSpeech}
              onChange={event => setAutoSpeech(event.target.checked)} /><span className="switch" /> Speak entries when confirmed</label>
            {!hasSpeech && <p className="subtle">Speech synthesis is unavailable in this browser.</p>}
            {speechError && <p role="alert" className="result-reason">{speechError}</p>}
          </section>
        </aside>
      </div>
      <div className="notice limitation"><CircleHelp size={17}/><span>Sign one sign at a time. Unsupported signs may be mistaken for a supported sign. Review each prediction before speaking it.</span></div>
      {info && <div className="benchmark-strip">
        <div><strong>{info.signs.length}</strong><span>Supported signs</span></div>
        <div><strong>{percent(info.benchmark.top1_accuracy, 2)}</strong><span>Held-out top-1</span></div>
        <div><strong>{percent(info.benchmark.top3_accuracy, 2)}</strong><span>Held-out top-3</span></div>
        <button className="quiet-link" onClick={() => setView('Model info')}>Offline evaluation <ArrowUpRight size={15}/></button>
      </div>}
      </div>

      {view === 'Dictionary' && <section>
        <div className="page-heading"><div><h1>Supported signs</h1><p>Search the frozen model’s 40-sign vocabulary by display name or gloss.</p></div></div>
        <div className="dictionary-search"><Search size={18}/><input autoFocus aria-label="Search signs" placeholder="Search signs" value={query} onChange={event => setQuery(event.target.value)} /></div>
        <p className="dictionary-count" role="status">{signs.length} {signs.length === 1 ? 'sign' : 'signs'}</p>
        {signs.length > 0 ? <div className="dictionary-grid">{signs.map(sign => <div className="card dictionary-entry" key={sign.gloss}>
          <span className="small-icon"><LibraryBig size={16}/></span><div><strong>{sign.name}</strong><code>{sign.gloss}</code></div>
        </div>)}</div> : <div className="card dictionary-entry">No supported signs match your search.</div>}
      </section>}

      {view === 'Model info' && <section>
        <div className="page-heading"><div><h1>Model evaluation</h1><p>Frozen two-layer GRU-128 with Phase 3.1 landmark preprocessing.</p></div></div>
        <div className="notice limitation"><CircleHelp size={17}/><span>These results come from a held-out dataset. Live accuracy varies with the signer, framing, lighting, and how a sign is captured.</span></div>
        {info && <div className="metric-grid">
          {[
            ['Supported ASL signs', info.signs.length],
            ['Held-out top-1 accuracy', percent(info.benchmark.top1_accuracy, 2)],
            ['Held-out top-3 accuracy', percent(info.benchmark.top3_accuracy, 2)],
            ['Macro F1', info.benchmark.macro_f1.toFixed(4)],
            ['Held-out clips', info.benchmark.clips],
            ['Unseen signers', info.benchmark.unseen_signers],
            ['Checkpoint size', (info.benchmark.checkpoint_bytes / 1_000_000).toFixed(3) + ' MB'],
          ].map(([label, value]) => <div className="card metric" key={label}><strong>{value}</strong><span>{label}</span></div>)}
        </div>}
        <div className="card model-note">
          <h2>Reading predictions</h2>
          <p>The confidence cutoff is {info ? percent(info.threshold) : '50%'}. SignBridge also checks motion, landmark coverage, and agreement across temporal views. Supported alternatives can still be selected for uncertain results.</p>
          <p>Unsupported signs were outside the held-out benchmark and may receive a confident prediction for a supported sign.</p>
        </div>
      </section>}
      <span className="sr-only" aria-live="polite">{announcement}</span>
      <footer><span>SignBridge</span><span>Local recognition · ASL Citizen benchmark</span></footer>
    </main>
  </>
}

createRoot(document.getElementById('root')!).render(<App />)
