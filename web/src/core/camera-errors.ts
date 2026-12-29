/** Map getUserMedia failures to states the UI can explain and recover from. */

export type CameraProblem = 'denied' | 'not_found' | 'in_use' | 'insecure' | 'unsupported' | 'disconnected' | 'unknown';

export interface CameraProblemInfo {
  kind: CameraProblem;
  title: string;
  detail: string;
  canRetry: boolean;
}

export function classifyCameraError(err: unknown, secureContext: boolean, hasMediaDevices: boolean): CameraProblem {
  if (!secureContext) return 'insecure';
  if (!hasMediaDevices) return 'unsupported';
  const name = err && typeof err === 'object' && 'name' in err ? String((err as { name: unknown }).name) : '';
  switch (name) {
    case 'NotAllowedError':
    case 'PermissionDeniedError':
      return 'denied';
    case 'NotFoundError':
    case 'DevicesNotFoundError':
    case 'OverconstrainedError':
      return 'not_found';
    case 'NotReadableError':
    case 'TrackStartError':
    case 'AbortError':
      return 'in_use';
    case 'SecurityError':
      return 'insecure';
    default:
      return 'unknown';
  }
}

export function describeCameraProblem(kind: CameraProblem): CameraProblemInfo {
  switch (kind) {
    case 'denied':
      return {
        kind,
        title: 'Camera access was blocked',
        detail:
          'Allow camera access for this site using the camera icon in the address bar (or your browser’s site settings), then try again. You can also analyse a photo or video file instead.',
        canRetry: true,
      };
    case 'not_found':
      return {
        kind,
        title: 'No camera found',
        detail: 'Connect a camera, or pick a different one from the list, then try again. You can also analyse a file instead.',
        canRetry: true,
      };
    case 'in_use':
      return {
        kind,
        title: 'The camera is busy',
        detail: 'Another app or tab may be using it. Close video calls or other camera apps, then try again.',
        canRetry: true,
      };
    case 'insecure':
      return {
        kind,
        title: 'Camera needs a secure connection',
        detail: 'Browsers only allow camera access over HTTPS or on localhost. Open the app via http://localhost:8000 or an HTTPS URL.',
        canRetry: false,
      };
    case 'unsupported':
      return {
        kind,
        title: 'This browser can’t use the camera here',
        detail: 'Try a current version of Chrome, Edge, Firefox or Safari. You can still analyse a file.',
        canRetry: false,
      };
    case 'disconnected':
      return {
        kind,
        title: 'The camera stopped',
        detail: 'The camera was disconnected or turned off by the system. Reconnect it and start again.',
        canRetry: true,
      };
    default:
      return {
        kind,
        title: 'The camera could not start',
        detail: 'Something unexpected went wrong. Try again, choose another camera, or reload the page.',
        canRetry: true,
      };
  }
}
