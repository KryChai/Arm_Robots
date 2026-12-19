"""Render autofocus samples for the existing independent image viewer."""
import cv2


class FocusPreview:
    def __init__(self, session, workpoint, *, enabled):
        self.session = session
        self.workpoint = workpoint
        self.enabled = enabled
        self.last_image = None

    def update(self, image, phase, focus, *, regions=(), score=None, best=None, points=()):
        if not self.enabled:
            return
        # Draw on a display-sized copy, keeping the original pixels for scoring/detection.
        height, width = image.shape[:2]
        scale = min(1., 1280 / width, 720 / height)
        preview = cv2.resize(image, (round(width*scale), round(height*scale)), interpolation=cv2.INTER_AREA)
        if preview.ndim == 2:
            preview = cv2.cvtColor(preview, cv2.COLOR_GRAY2BGR)
        for rows, columns in regions:
            start = (round(columns.start*scale), round(rows.start*scale))
            end = (round((columns.stop-1)*scale), round((rows.stop-1)*scale))
            cv2.rectangle(preview, start, end, (0, 220, 255), 1, cv2.LINE_AA)
        for point in points:
            xy = tuple(round(float(value)*scale) for value in point)
            cv2.drawMarker(preview, xy, (70, 240, 70), cv2.MARKER_CROSS, 10, 1, cv2.LINE_AA)
        preview = cv2.copyMakeBorder(preview, 82, 0, 0, 0, cv2.BORDER_CONSTANT, value=(20, 20, 20))
        score_text = '--' if score is None else f'{score:.2f}'
        lines = [f'Autofocus | {self.workpoint} | {phase}',
                 f'Focus {focus} | Tenengrad {score_text}']
        if best is not None:
            lines[1] += f' | Best focus {best}'
        lines.append('Yellow: scoring regions | Green: detected holes | Close / Q / Esc: hide viewer')
        for line, y in zip(lines, (22, 46, 70)):
            cv2.putText(preview, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, .5,
                        (240, 240, 240), 1, cv2.LINE_AA)
        self.last_image = preview
        self.enabled = self.session._show_live(preview, window='Autofocus live view')

    def stopped(self):
        if self.enabled and self.last_image is not None:
            image = self.last_image.copy()
            cv2.rectangle(image, (0, 0), (image.shape[1]-1, 30), (20, 20, 20), -1)
            cv2.putText(image, 'Autofocus stopped - see terminal for details', (12, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, .5, (80, 160, 255), 1, cv2.LINE_AA)
            self.enabled = self.session._show_live(image, window='Autofocus live view')
