import { test } from 'node:test'
import assert from 'node:assert/strict'
import { mkdir, writeFile } from 'node:fs/promises'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { chromium, expect } from '@playwright/test'

const url = process.env.SIGNBRIDGE_URL || 'http://127.0.0.1:8000'
const clip = fileURLToPath(new URL('../../data/ASL_Citizen/videos/7535449770372906-THANK%20YOU.mp4', import.meta.url))
const testPin = process.env.SIGNBRIDGE_TEST_TLS_SPKI
if (testPin && new URL(url).origin !== 'https://127.0.0.1:8443') {
  throw new Error('The test certificate pin is scoped to the disposable loopback HTTPS test.')
}
const openBrowser = (args = []) => chromium.launch({
  channel: process.env.SIGNBRIDGE_CHROME_CHANNEL || 'chrome',
  args: testPin ? [...args, '--ignore-certificate-errors-spki-list=' + testPin] : args,
})

test('real video replay, transcript corrections, speech and dictionary', { timeout: 35_000 }, async () => {
  const browser = await openBrowser()
  try {
    const page = await browser.newPage({ viewport: { width: 1440, height: 950 } })
    await page.addInitScript(() => {
      window.speechCalls = []
      const engine = window.speechSynthesis
      const speak = engine.speak.bind(engine)
      engine.speak = utterance => {
        const call = { text: utterance.text, status: [] }
        window.speechCalls.push(call)
        utterance.addEventListener('start', () => call.status.push('start'))
        utterance.addEventListener('end', () => call.status.push('end'))
        utterance.addEventListener('error', event => call.status.push(event.error))
        return speak(utterance)
      }
    })
    await page.goto(url)
    await expect(page.getByText('Local server ready')).toBeVisible()
    const recording = process.env.SIGNBRIDGE_RECORD_DIR
    let screencast
    const frames = []
    if (recording) {
      await mkdir(recording, { recursive: true, mode: 0o700 })
      screencast = await page.context().newCDPSession(page)
      screencast.on('Page.screencastFrame', ({ data, metadata, sessionId }) => {
        frames.push({ data, time: metadata.timestamp })
        void screencast.send('Page.screencastFrameAck', { sessionId }).catch(() => {})
      })
      await screencast.send('Page.startScreencast', { format: 'jpeg', quality: 75, maxWidth: 1280, maxHeight: 850 })
    }
    if (process.env.SIGNBRIDGE_SCREENSHOT) await page.screenshot({ path: process.env.SIGNBRIDGE_SCREENSHOT, fullPage: true })
    await page.getByLabel('Choose a local clip').setInputFiles(clip)
    const analyze = page.getByRole('button', { name: 'Analyze clip' })
    await expect(analyze).toBeEnabled()
    await analyze.click()
    await expect(page.getByRole('group', { name: 'Top three predictions' })).toBeVisible({ timeout: 12_000 })
    const alternatives = page.getByRole('group', { name: 'Top three predictions' }).getByRole('button')
    await expect(alternatives).toHaveCount(3)
    await expect(alternatives.first()).toContainText('Thank you')
    await expect(page.getByRole('checkbox', { name: 'Speak entries when confirmed' })).not.toBeChecked()
    await page.getByRole('button', { name: 'Add to transcript' }).click()
    await expect(page.getByRole('list', { name: 'Confirmed transcript' })).toContainText('Thank you')
    assert.equal(await page.evaluate(() => window.speechCalls.length), 0)
    await page.getByRole('button', { name: 'Speak', exact: true }).click()
    await page.waitForFunction(() => window.speechCalls[0]?.status.includes('end'))
    assert.equal(await page.evaluate(() => window.speechCalls[0].text), 'Thank you')
    await page.getByRole('checkbox', { name: 'Speak entries when confirmed' }).check()
    await alternatives.nth(1).click()
    await page.getByRole('button', { name: 'Replace in transcript' }).click()
    await page.waitForFunction(() => window.speechCalls[1]?.status.includes('end'))
    const transcript = page.getByRole('list', { name: 'Confirmed transcript' })
    await expect(transcript.getByRole('listitem')).toHaveCount(1)
    await page.getByRole('button', { name: 'Undo' }).click()
    await expect(transcript).toContainText('Thank you')
    await page.getByRole('button', { name: 'Edit Thank you' }).click()
    const entry = page.getByLabel('Edit transcript entry 1')
    await entry.fill('Thank you for watching')
    await entry.press('Enter')
    await expect(transcript).toContainText('Thank you for watching')
    await page.getByRole('button', { name: 'Clear' }).click()
    await expect(page.getByText('Confirm a prediction to add it here.')).toBeVisible()
    console.log('Native speech events:', await page.evaluate(() => window.speechCalls))
    await page.getByRole('button', { name: 'Dictionary', exact: true }).click()
    await expect(page.getByText('40 signs', { exact: true })).toBeVisible()
    if (process.env.SIGNBRIDGE_DICTIONARY_SCREENSHOT) {
      await page.screenshot({ path: process.env.SIGNBRIDGE_DICTIONARY_SCREENSHOT })
    }
    await page.getByRole('searchbox', { name: 'Search signs' }).or(page.getByRole('textbox', { name: 'Search signs' })).fill('THANKYOU')
    await expect(page.getByText('1 sign', { exact: true })).toBeVisible()
    await expect(page.getByText('THANKYOU', { exact: true })).toBeVisible()
    await page.getByRole('button', { name: 'Model info', exact: true }).click()
    await expect(page.getByText('0.7557')).toBeVisible()
    if (screencast) {
      await screencast.send('Page.stopScreencast')
      await writeFile(join(recording, 'frames.json'), JSON.stringify(frames), { mode: 0o600 })
    }
    await page.setViewportSize({ width: 390, height: 844 })
    await page.getByRole('button', { name: 'Studio', exact: true }).click()
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true)
    if (process.env.SIGNBRIDGE_MOBILE_SCREENSHOT) await page.screenshot({ path: process.env.SIGNBRIDGE_MOBILE_SCREENSHOT, fullPage: true })
  } finally {
    await browser.close()
  }
})

test('camera denial, granted preview, interruption and restart', { timeout: 30_000 }, async () => {
  const browser = await openBrowser(['--use-fake-device-for-media-stream'])
  try {
    const context = await browser.newContext()
    const page = await context.newPage()
    let route
    await page.routeWebSocket('**/ws/recognize', socket => {
      route = socket
      socket.connectToServer()
    })
    const cdp = await context.newCDPSession(page)
    const { targetInfo } = await cdp.send('Target.getTargetInfo')
    await cdp.send('Browser.setPermission', {
      origin: new URL(url).origin, browserContextId: targetInfo.browserContextId,
      permission: { name: 'camera' }, setting: 'denied',
    })
    await page.goto(url)
    await expect(page.getByText('Local server ready')).toBeVisible()
    await page.getByRole('button', { name: 'Start camera' }).click()
    await expect(page.getByRole('alert')).toContainText('Camera permission was denied.')
    await context.grantPermissions(['camera'], { origin: new URL(url).origin })
    await page.getByRole('button', { name: 'Start camera' }).click()
    await expect(page.getByText('Camera live').or(page.getByRole('alert'))).toBeVisible()
    assert.equal(await page.getByRole('alert').count(), 0, await page.getByRole('alert').allTextContents())
    await expect(page.getByRole('button', { name: 'Record sign' })).toBeEnabled()
    await expect(page.getByRole('combobox', { name: 'Camera device' })).toBeDisabled()
    await page.getByRole('button', { name: 'Record sign' }).click()
    await expect(page.getByText('Sign now', { exact: true })).toBeVisible()
    await route.close({ code: 1001 })
    await expect(page.getByRole('alert')).toContainText('Connection lost.')
    await expect(page.getByText('Camera is off')).toBeVisible()
    assert.equal(await page.locator('video').evaluate(video => video.srcObject), null)
    await page.getByRole('button', { name: 'Start camera' }).click()
    await expect(page.getByRole('button', { name: 'Stop camera' })).toBeVisible()
    await page.getByRole('button', { name: 'Stop camera' }).click()
    await expect(page.getByText('Camera is off')).toBeVisible()
  } finally {
    await browser.close()
  }
})

test('physical camera sends valid frames and completes a timed capture', {
  skip: process.env.SIGNBRIDGE_TEST_CAMERA !== '1',
  timeout: 35_000,
}, async () => {
  const browser = await openBrowser()
  try {
    const context = await browser.newContext({ permissions: ['camera'] })
    const page = await context.newPage()
    await page.goto(url)
    await page.getByRole('button', { name: 'Start camera' }).click()
    assert.equal(await page.evaluate(() => isSecureContext), true)
    await expect(page.getByText('Camera live')).toBeVisible({ timeout: 10_000 })
    const record = page.getByRole('button', { name: 'Record sign' })
    await expect(record).toBeEnabled()
    const camera = await page.locator('video').evaluate(async video => {
      const track = video.srcObject.getVideoTracks()[0]
      const frames = await new Promise(resolve => video.requestVideoFrameCallback((_, first) =>
        video.requestVideoFrameCallback((_, second) => resolve(second.presentedFrames - first.presentedFrames))))
      return { device: track.label, width: video.videoWidth, height: video.videoHeight, frames }
    })
    assert.ok(camera.width > 0 && camera.height > 0 && camera.frames > 0)
    console.log('Physical capture:', camera)
    await record.click()
    const result = page.getByRole('region', { name: 'Recognition' })
    await expect(result.getByRole('status')).toHaveText(/^(Recognized|Uncertain)$/, { timeout: 12_000 })
    console.log('Physical timed capture:', await result.getByRole('status').innerText())
    await page.getByRole('button', { name: 'Stop camera' }).click()
    await expect(page.getByText('Camera is off')).toBeVisible()
  } finally {
    await browser.close()
  }
})

test('camera stream tracks hands and recognizes separate repeats through speech', {
  skip: !process.env.SIGNBRIDGE_TEST_CAMERA_FIXTURE,
  timeout: 40_000,
}, async () => {
  const browser = await openBrowser([
    '--use-fake-device-for-media-stream',
    '--use-file-for-fake-video-capture=' + process.env.SIGNBRIDGE_TEST_CAMERA_FIXTURE,
  ])
  try {
    const page = await browser.newPage({ permissions: ['camera'] })
    let overlayFrames = 0
    const results = []
    let processingAt = 0
    page.on('websocket', socket => {
      if (!socket.url().endsWith('/ws/recognize')) return
      socket.on('framereceived', ({ payload }) => {
        if (typeof payload !== 'string') return
        const message = JSON.parse(payload)
        if (message.landmarks?.some(hand => hand.points.length === 21)) overlayFrames++
        if (!processingAt && message.status?.state === 'Processing') processingAt = performance.now()
        if (message.type === 'result') {
          results.push({ label: message.result.gloss, processing_ms: Math.round(performance.now() - processingAt) })
          processingAt = 0
        }
      })
    })
    await page.addInitScript(() => {
      window.spoken = []
      const speak = speechSynthesis.speak.bind(speechSynthesis)
      speechSynthesis.speak = utterance => {
        utterance.addEventListener('end', () => window.spoken.push(utterance.text))
        speak(utterance)
      }
    })
    await page.goto(url)
    await page.getByRole('button', { name: 'Automatic' }).click()
    await page.getByRole('checkbox', { name: 'Landmarks' }).check()
    await page.getByRole('button', { name: 'Start camera' }).click()
    const transcript = page.getByRole('list', { name: 'Confirmed transcript' })
    const candidates = page.getByRole('group', { name: 'Top three predictions' })
    for (let count = 1; count <= 2; count++) {
      const confirm = page.getByRole('button', { name: 'Add to transcript' })
      await expect(confirm).toBeEnabled({ timeout: 15_000 })
      await expect(candidates.getByRole('button').first()).toContainText('Dog')
      await confirm.click()
      await expect(transcript.getByRole('listitem')).toHaveCount(count)
    }
    assert.ok(overlayFrames >= 4, 'Expected landmark overlays across multiple camera frames')
    assert.deepEqual(results.map(result => result.label), ['DOG1', 'DOG1'])
    await page.getByRole('button', { name: 'Speak', exact: true }).click()
    await page.waitForFunction(() => window.spoken.includes('Dog. Dog'))
    await page.getByRole('button', { name: 'Stop camera' }).click()
    console.log('Camera replay hand overlay frames and boundary-to-result timings:', overlayFrames, results)
  } finally {
    await browser.close()
  }
})
