
import torch
import torch.nn.functional as F


class GradCAM:

    def __init__(self, model, target_layer):

        self.model = model
        self.activations = None

        self.handle = target_layer.register_forward_hook(
            self._capture_activation
        )

    def _capture_activation(self, module, inputs, output):

        self.activations = output

    @torch.enable_grad()
    def generate(self, image_tensor, class_index=None):

        self.model.eval()

        self.model.zero_grad(set_to_none=True)

        image_tensor = (
            image_tensor.detach()
            .clone()
            .requires_grad_(True)
        )

        output = self.model(image_tensor)

        # Classification output: [1, number_of_classes]

        if output.ndim == 2 and output.shape[1] > 1:

            if class_index is None:

                class_index = int(
                    output.argmax(dim=1).item()
                )

            target = output[0, class_index]

        # Regression output: [1] or [1, 1]

        else:

            target = output.reshape(-1)[0]

        gradients = torch.autograd.grad(
            target,
            self.activations
        )[0]

        weights = gradients.mean(
            dim=(2, 3),
            keepdim=True
        )

        cam = (
            weights * self.activations
        ).sum(dim=1, keepdim=True)

        cam = F.relu(cam)

        cam = F.interpolate(
            cam,
            size=image_tensor.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

        cam = cam[0, 0].detach().cpu()

        cam = cam - cam.min()

        maximum = cam.max()

        if maximum > 0:

            cam = cam / maximum

        return cam.numpy(), output.detach().cpu()

    def close(self):

        self.handle.remove()
        self.activations = None
