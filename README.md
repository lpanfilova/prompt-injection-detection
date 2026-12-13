## TensorBoard

[Team TensorBoard dashboard](https://huggingface.co/sjsu-prompt-injection-detection/pid-detector/tensorboard)

After a training and evaluation run, download its results artifact from GitHub Actions, extract it, and start TensorBoard from the directory containing `runs/`.

```sh
tensorboard --logdir runs/
```
