import unittest

import cv2
from starlette.websockets import WebSocketDisconnect
from fastapi.testclient import TestClient

from verify_recognition import REPEAT, read_video
from web_app import HEADER, app, decode_frame


def packet(sequence, time_ms, frame):
    rgba = cv2.cvtColor(frame, cv2.COLOR_BGR2RGBA)
    height, width = rgba.shape[:2]
    return HEADER.pack(sequence, width, height, time_ms) + rgba.tobytes()


def initialize(socket, mode='manual', fps=30, overlay=False):
    socket.send_json({'type': 'init', 'source': 'video', 'mode': mode, 'fps': fps, 'overlay': overlay})
    message = socket.receive_json()
    assert message['status']['state'] == 'Idle'


def transmit(socket, index, fps, frame):
    sequence = index + 1
    socket.send_bytes(packet(sequence, round(index*1000/fps), frame))
    message = socket.receive_json()
    assert message['type'] == 'frame' and message['sequence'] == sequence, message
    return message


def wait_result(socket):
    while (message := socket.receive_json())['type'] != 'result':
        if message['type'] == 'error':
            raise AssertionError(message)
    return message['result']


class WebRecognitionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.video, cls.fps = read_video(REPEAT)

    def test_info_real_manual_inference_overlay_and_disconnect(self):
        with TestClient(app) as browser:
            info = browser.get('/api/info').json()
            self.assertEqual(len(info['signs']), 40)
            self.assertEqual(info['threshold'], .5)
            self.assertEqual(info['benchmark']['clips'], 483)
            self.assertEqual(len(info['handConnections']), 21)
            with browser.websocket_connect('/ws/recognize') as socket:
                initialize(socket, fps=self.fps, overlay=True)
                first = transmit(socket, 0, self.fps, self.video[0])
                self.assertIsInstance(first['landmarks'], list)
                socket.send_json({'type': 'manual'})
                self.assertEqual(socket.receive_json()['status']['state'], 'Signing')
                saw_hand = False
                for index, frame in enumerate(self.video[1:], 1):
                    reply = transmit(socket, index, self.fps, frame)
                    for landmark in reply['landmarks'] or []:
                        self.assertEqual(len(landmark['points']), 21)
                        saw_hand = True
                self.assertTrue(saw_hand)
                socket.send_json({'type': 'manual'})
                result = wait_result(socket)
                self.assertEqual(result['gloss'], 'DOG1')
                self.assertEqual(len(result['candidates']), 3)
                self.assertGreater(result['total_ms'], 0)
            with browser.websocket_connect('/ws/recognize') as socket:
                initialize(socket, fps=self.fps)
                self.assertFalse(transmit(socket, 0, self.fps, self.video[0])['status']['countdownMs'])

    def test_native_automatic_separate_repeats(self):
        hold = round(1.3 * self.fps)
        frames = [self.video[0]]*hold + self.video + [self.video[-1]]*hold + self.video + [self.video[-1]]*hold
        results = []
        with TestClient(app) as browser, browser.websocket_connect('/ws/recognize') as socket:
            initialize(socket, mode='auto', fps=self.fps)
            for index, frame in enumerate(frames):
                state = transmit(socket, index, self.fps, frame)['status']['state']
                if state == 'Processing':
                    result = wait_result(socket)
                    results.append((result['event_id'], result['gloss']))
            self.assertEqual(results, [(1, 'DOG1'), (2, 'DOG1')])

    def test_automatic_replay_without_quiet_ending_resolves(self):
        hold = round(1.3 * self.fps)
        frames = [self.video[0]] * hold + self.video
        with TestClient(app) as browser, browser.websocket_connect('/ws/recognize') as socket:
            initialize(socket, mode='auto', fps=self.fps)
            for index, frame in enumerate(frames):
                if transmit(socket, index, self.fps, frame)['status']['state'] == 'Signing':
                    break
            else:
                self.fail("Development clip never started an automatic event")
            socket.send_json({'type': 'end'})
            result = wait_result(socket)
            self.assertEqual(result['state'], 'Uncertain')
            self.assertIn('quiet sign boundary', result['reason'])

    def test_rejects_cross_origin_and_unknown_hosts(self):
        with TestClient(app) as browser:
            self.assertEqual(browser.get('/api/info', headers={'host': 'wrong.example'}).status_code, 400)
            with self.assertRaises(WebSocketDisconnect) as error:
                with browser.websocket_connect('/ws/recognize', headers={'origin': 'https://testserver'}):
                    self.fail("Accepted an origin with the wrong scheme")
            self.assertEqual(error.exception.code, 1008)

    def test_transport_preserves_orientation_and_rejects_invalid_bytes(self):
        index, time_ms, pixels = decode_frame(packet(1, 10, self.video[0]))
        self.assertEqual((index, time_ms), (1, 10))
        self.assertTrue((pixels == self.video[0]).all())
        with self.assertRaisesRegex(ValueError, 'Invalid frame'):
            decode_frame(HEADER.pack(1, 1200, 1200, 0) + bytes(40))
        with TestClient(app) as browser, browser.websocket_connect('/ws/recognize') as socket:
            initialize(socket)
            socket.send_bytes(b'bad frame')
            self.assertEqual(socket.receive_json()['type'], 'error')
            reply = transmit(socket, 0, self.fps, self.video[0])
            self.assertTrue(reply['status']['hasFrame'])


if __name__ == '__main__':
    unittest.main()
