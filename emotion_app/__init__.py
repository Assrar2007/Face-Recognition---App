"""Expression Lens: tooling and server for a 7-class facial-expression classifier.

The package is split so each piece can be tested on its own:

- ``labels``      label order and display names (the model's output contract)
- ``contract``    the model I/O contract shared with the browser (model.json)
- ``preprocess``  face crop geometry, grayscale conversion, resize, normalisation
- ``postprocess`` turning raw scores into a top category + certainty summary
- ``convert``     Keras .h5 -> ONNX conversion without TensorFlow, with validation
- ``inference``   loading and running the ONNX model (server-side tooling, evaluation)
- ``evaluate``    an evaluation CLI for user-supplied, appropriately licensed data
- ``server``      FastAPI app that serves the web UI and model files
"""

__version__ = "1.0.0"
