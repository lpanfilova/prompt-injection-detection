[Open the deployed Markdown detector](https://sjsu-prompt-injection-detection.streamlit.app/) · [Cloud training and validation](https://github.com/sjsu-prompt-injection-detection/prompt-injection-detection/actions/workflows/pipeline.yml) · [Reproduce the deployment](app/README.md)

## TensorBoard

[Team TensorBoard dashboard](https://huggingface.co/sjsu-prompt-injection-detection/pid-detector/tensorboard)

After a training and evaluation run, download its results artifact from GitHub Actions, extract it, and start TensorBoard from the directory containing `runs/`.

```sh
tensorboard --logdir runs/
```
