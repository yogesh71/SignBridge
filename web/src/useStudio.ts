import { useEffect, useRef, useState } from 'react'

export type State = 'Idle' | 'Signing' | 'Processing' | 'Recognized' | 'Uncertain'
export type Mode = 'manual' | 'auto'
export type Source = 'camera' | 'video'
export type Sign = { gloss: string; name: string }
export type Candidate = { gloss: string; score: number }
export type Hand = { side: 'Left' | 'Right'; points: [number, number][] }
export type Status = { state: State; mode: Mode; hasFrame: boolean; countdownMs: number }
export type Result = { event_id: number; state: State; gloss: string | null; reason: string; candidates: Candidate[]; total_ms: number; key: string }
export type Info = {
  signs: Sign[]
  threshold: number
  benchmark: { top1_accuracy: number; top3_accuracy: number; macro_f1: number; clips: number; unseen_signers: number; checkpoint_bytes: number }
  handConnections: [number, number][]
}

type Message = { type: string; status?: Status; result?: Omit<Result, 'key'>; landmarks?: Hand[] | null; sequence?: number; message?: string }
const idle: Status = { state: 'Idle', mode: 'manual', hasFrame: false, countdownMs: 0 }
const socketUrl = () => new URL('/ws/recognize', location.origin.replace(/^http/, 'ws'))

export function useStudio(connections: [number, number][]) {
  const video = useRef<HTMLVideoElement>(null)
  const overlay = useRef<HTMLCanvasElement>(null)
  const ws = useRef<WebSocket | null>(null)
  const cancelPump = useRef<(() => void) | null>(null)
  const media = useRef<MediaStream | null>(null)
  const objectUrl = useRef<string | null>(null)
  const generation = useRef(0)
  const modeRef = useRef<Mode>('manual')
  const statusRef = useRef(idle)
  const showOverlay = useRef(false)
  const edges = useRef(connections)
  edges.current = connections
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([])
  const [device, setDevice] = useState('')
  const [source, setSource] = useState<Source | null>(null)
  const [connection, setConnection] = useState<'Offline' | 'Connecting' | 'Connected' | 'Disconnected'>('Offline')
  const [starting, setStarting] = useState(false)
  const [mode, setMode] = useState<Mode>('manual')
  const [status, setStatus] = useState(idle)
  const [result, setResult] = useState<Result | null>(null)
  const [error, setError] = useState('')
  const [landmarks, setLandmarks] = useState(false)
  const [clipName, setClipName] = useState('')
  const [clipEnded, setClipEnded] = useState(false)

  async function cameras() {
    if (!navigator.mediaDevices?.enumerateDevices) return
    try {
      setDevices((await navigator.mediaDevices.enumerateDevices()).filter(entry => entry.kind === 'videoinput'))
    } catch {
      setDevices([])
    }
  }

  function clearOverlay() {
    const canvas = overlay.current
    canvas?.getContext('2d')?.clearRect(0, 0, canvas.width, canvas.height)
  }

  function release() {
    const socket = ws.current
    ws.current = null
    socket?.close()
    cancelPump.current?.()
    cancelPump.current = null
    media.current?.getTracks().forEach(track => track.stop())
    media.current = null
    if (video.current) {
      video.current.pause()
      video.current.srcObject = null
      video.current.removeAttribute('src')
      video.current.load()
    }
    if (objectUrl.current) URL.revokeObjectURL(objectUrl.current)
    objectUrl.current = null
    clearOverlay()
  }

  function stop() {
    generation.current++
    release()
    setConnection('Offline')
    setSource(null)
    setStarting(false)
    setClipEnded(false)
    statusRef.current = { ...idle, mode: modeRef.current }
    setStatus(statusRef.current)
  }

  useEffect(() => {
    void cameras()
    const refresh = () => { void cameras() }
    navigator.mediaDevices?.addEventListener('devicechange', refresh)
    return () => {
      generation.current++
      release()
      navigator.mediaDevices?.removeEventListener('devicechange', refresh)
    }
  }, [])

  function draw(hands: Hand[]) {
    const canvas = overlay.current
    const preview = video.current
    if (!canvas || !preview?.videoWidth) return
    if (canvas.width !== preview.videoWidth || canvas.height !== preview.videoHeight) {
      canvas.width = preview.videoWidth
      canvas.height = preview.videoHeight
    }
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    ctx.clearRect(0, 0, canvas.width, canvas.height)
    const { width, height } = canvas
    ctx.lineWidth = Math.max(width / 260, 1.8)
    for (const hand of hands) {
      const points = hand.points.map(([x, y]) => [x * width, y * height])
      ctx.strokeStyle = ctx.fillStyle = hand.side === 'Left' ? '#c9f779' : '#95ddff'
      for (const [a, b] of edges.current) {
        if (!points[a] || !points[b]) continue
        ctx.beginPath()
        ctx.moveTo(points[a][0], points[a][1])
        ctx.lineTo(points[b][0], points[b][1])
        ctx.stroke()
      }
      for (const [x, y] of points) {
        ctx.beginPath()
        ctx.arc(x, y, Math.max(width / 210, 2), 0, Math.PI * 2)
        ctx.fill()
      }
    }
  }

  function send(command: object) {
    if (ws.current?.readyState !== WebSocket.OPEN) return false
    ws.current.send(JSON.stringify(command))
    return true
  }

  function connect(kind: Source, fps: number, token: number) {
    const preview = video.current!
    const socket = new WebSocket(socketUrl())
    ws.current = socket
    let sequence = 0
    let outstanding = 0
    let last = -Infinity
    let loop = 0
    let timer = 0
    let ackTimeout = 0
    let startupTimeout = 0
    const frameCanvas = document.createElement('canvas')
    const ctx = frameCanvas.getContext('2d', { willReadFrequently: true })
    const key = crypto.randomUUID()

    function transmit(timestamp: number) {
      if (!ctx || socket.readyState !== WebSocket.OPEN || outstanding || socket.bufferedAmount ||
          preview.readyState < 2 || !preview.videoWidth || timestamp - last < 26) return
      const scale = Math.min(1, 1280 / Math.max(preview.videoWidth, preview.videoHeight))
      const width = Math.max(1, Math.round(preview.videoWidth * scale))
      const height = Math.max(1, Math.round(preview.videoHeight * scale))
      if (frameCanvas.width !== width || frameCanvas.height !== height) {
        frameCanvas.width = width
        frameCanvas.height = height
      }
      ctx.drawImage(preview, 0, 0, width, height)
      const packet = new Uint8Array(20 + width * height * 4)
      const header = new DataView(packet.buffer)
      header.setUint32(0, ++sequence, true)
      header.setUint32(4, width, true)
      header.setUint32(8, height, true)
      header.setFloat64(12, Math.max(0, timestamp), true)
      packet.set(ctx.getImageData(0, 0, width, height).data, 20)
      socket.send(packet)
      outstanding = sequence
      last = timestamp
      ackTimeout = window.setTimeout(() => socket.close(), 3500)
    }

    function tick(now: number, presented?: VideoFrameCallbackMetadata) {
      if (token !== generation.current || ws.current !== socket) return
      if (!preview.paused) transmit(kind === 'camera' ? now : (presented?.mediaTime ?? preview.currentTime) * 1000)
      if (preview.requestVideoFrameCallback) loop = preview.requestVideoFrameCallback(tick)
      else loop = requestAnimationFrame(tick)
    }

    function disconnected(message: string) {
      if (ws.current !== socket) return
      stop()
      setConnection('Disconnected')
      setError(message)
    }

    socket.onopen = () => {
      window.clearTimeout(startupTimeout)
      if (ws.current !== socket) return
      send({ type: 'init', source: kind, mode: modeRef.current, fps, overlay: showOverlay.current })
      setConnection('Connected')
      setStarting(false)
      // A paused local clip still needs a first frame before the user can run it.
      timer = window.setInterval(() => {
        if (last < 0) transmit(kind === 'video' ? preview.currentTime * 1000 : performance.now())
      }, 50)
      tick(performance.now())
    }

    socket.onmessage = event => {
      if (ws.current !== socket) return
      const data: Message = JSON.parse(event.data)
      if (data.status) {
        statusRef.current = data.status
        setStatus(data.status)
      }
      if (data.type === 'frame') {
        if (data.sequence === outstanding) {
          outstanding = 0
          window.clearTimeout(ackTimeout)
        }
        if (showOverlay.current && data.landmarks) draw(data.landmarks)
      } else if (data.result) {
        setResult({ ...data.result, key: key + ':' + data.result.event_id })
      } else if (data.type === 'error') {
        setError(data.message || 'The recognition server returned an error.')
      }
    }
    socket.onclose = () => disconnected('Connection lost. Restart the camera or reopen the clip to try again.')
    startupTimeout = window.setTimeout(() => disconnected('The recognition server did not respond. Restart the local server and try again.'), 5000)
    cancelPump.current = () => {
      if (preview.cancelVideoFrameCallback) preview.cancelVideoFrameCallback(loop)
      else cancelAnimationFrame(loop)
      window.clearInterval(timer)
      window.clearTimeout(ackTimeout)
      window.clearTimeout(startupTimeout)
    }
  }

  async function startCamera() {
    if (!navigator.mediaDevices?.getUserMedia) {
      setError('Camera access needs a supported browser on localhost or HTTPS.')
      return
    }
    stop()
    const token = generation.current
    setStarting(true)
    setConnection('Connecting')
    setError('')
    setResult(null)
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: {
          ...(device ? { deviceId: { exact: device } } : { facingMode: 'user' }),
          width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30, max: 30 },
        },
      })
      if (token !== generation.current) {
        stream.getTracks().forEach(track => track.stop())
        return
      }
      media.current = stream
      const track = stream.getVideoTracks()[0]
      track.addEventListener('ended', () => {
        if (token !== generation.current) return
        stop()
        setError('The camera stopped. Select a camera and try again.')
      }, { once: true })
      const preview = video.current!
      preview.srcObject = stream
      await preview.play()
      if (token !== generation.current) return
      setSource('camera')
      void cameras()
      connect('camera', track.getSettings().frameRate || 30, token)
    } catch (problem) {
      if (token !== generation.current) return
      stop()
      const name = (problem as DOMException).name
      setError(name === 'NotAllowedError' || name === 'SecurityError'
        ? 'Camera permission was denied. Allow camera access in your browser and try again.'
        : name === 'NotFoundError' ? 'No camera was found. Connect a camera or replay a local clip.'
        : 'The camera couldn’t start. Check that it’s connected and available, then try again.')
    }
  }

  function loadClip(file: File) {
    stop()
    const token = generation.current
    setError('')
    setResult(null)
    setClipName(file.name)
    setSource('video')
    setConnection('Connecting')
    const preview = video.current!
    objectUrl.current = URL.createObjectURL(file)
    preview.src = objectUrl.current
    preview.load()
    connect('video', 30, token)
  }

  function clipProblem() {
    if (!objectUrl.current) return
    stop()
    setError('This clip could not be played. Try a browser-compatible MP4 or WebM file.')
  }

  async function capture() {
    if (!statusRef.current.hasFrame) return
    if (source === 'camera') {
      send({ type: 'manual' })
      return
    }
    if (source === 'video' && video.current?.paused && !clipEnded) {
      if (modeRef.current === 'manual' && !send({ type: 'manual' })) return
      try { await video.current.play() }
      catch { setError('Playback was blocked. Reopen the clip and try again.') }
    }
  }

  function ended() {
    if (source !== 'video') return
    send({ type: 'end' })
    setClipEnded(true)
  }

  function selectMode(value: Mode) {
    if (statusRef.current.state === 'Signing' || statusRef.current.state === 'Processing' || statusRef.current.countdownMs) return
    modeRef.current = value
    setMode(value)
    send({ type: 'mode', mode: value })
  }

  function toggleLandmarks(value: boolean) {
    showOverlay.current = value
    setLandmarks(value)
    clearOverlay()
    send({ type: 'overlay', enabled: value })
  }

  return { video, overlay, devices, device, setDevice, source, connection, starting, mode, status, result, error, landmarks,
    clipName, clipEnded, startCamera, stop, loadClip, clipProblem, capture, ended, selectMode, toggleLandmarks }
}
