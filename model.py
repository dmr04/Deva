import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

class ActionRecognitionModel(nn.Module):
    def __init__(self, hidden_size=256, num_classes=101):
        super(ActionRecognitionModel, self).__init__()
        cnn = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.cnn = nn.Sequential(*list(cnn.children())[:-1])  # Remove FC layer

        # Optionally freeze CNN
        for param in self.cnn.parameters():
            param.requires_grad = False

        self.lstm = nn.LSTM(input_size=512, hidden_size=hidden_size, num_layers=1, batch_first=True)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        batch_size, seq_len, c, h, w = x.size()
        cnn_embed_seq = []

        for t in range(seq_len):
            out = self.cnn(x[:, t, :, :, :])  # (B, 512, 1, 1)
            out = out.view(batch_size, -1)   # (B, 512)
            cnn_embed_seq.append(out)

        cnn_embed_seq = torch.stack(cnn_embed_seq, dim=1)  # (B, T, 512)
        lstm_out, _ = self.lstm(cnn_embed_seq)
        final_out = self.fc(lstm_out[:, -1, :])
        return final_out
