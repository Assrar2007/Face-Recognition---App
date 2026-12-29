# Vendored detector model

`blaze_face_short_range.tflite` is MediaPipe's BlazeFace short-range face detector
(float16, version 1), downloaded from Google's official model storage:

https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite

SHA-256: `b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f`

It is distributed by Google under the Apache License 2.0 (see the MediaPipe model card:
https://storage.googleapis.com/mediapipe-assets/MediaPipe%20BlazeFace%20Model%20Card%20(Short%20Range).pdf).
It only finds face bounding boxes; it does not identify people.
`scripts/prepare-assets.mjs` verifies this checksum on every build.
