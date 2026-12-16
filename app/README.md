# Demo app

Launch the local Gradio app from the repository root:

```bash
python -m app.app --config configs/pipeline_c.yaml
```

Then open <http://127.0.0.1:7860>. `--config` takes any pipeline YAML in `configs/`
(`pipeline_a.yaml`, `pipeline_b.yaml`, `pipeline_c.yaml` or a baseline); use
`--server-port` to change the port.

Upload a grayscale EL image (a dev image from `data/splits/dev.txt`, or an unseen cell). The
app runs the full pipeline through `src.pipeline.run`, the same code path that
`src.evaluate` scores, and shows:

- **Measurements** — decision (`defective` / `ok`), defect count, boxes, defect area as % of
  the cell, and the time of each stage;
- **Pipeline stages** — the input, the output of every configured stage (enhancement,
  restoration, frequency, segmentation, morphology) and the final mask;
- **Predicted boxes** drawn on the image.

For failure analysis, also upload the image's Pascal VOC XML annotation: the app then adds
the ground-truth count, box-union IoU and count error, and draws the ground-truth boxes.

Pipeline C takes about 0.3 s per 1024 × 1024 cell. Gradio tries to reach its analytics
server on start-up; set `GRADIO_ANALYTICS_ENABLED=False` to skip that when offline. Do not
commit raw images or annotations, and never open test-set images in the app before the
single final test run.
