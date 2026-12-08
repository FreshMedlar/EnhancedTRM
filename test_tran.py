import torch
import torch.nn as nn
import torch.optim as optim

class EmptyPosTran(nn.Module):
    def __init__(self, use_pos=False):
        super().__init__()
        self.use_pos = use_pos
        self.x_enc = nn.Linear(10, 64)
        self.y_enc = nn.Linear(1, 64)
        if use_pos:
            self.pos = nn.Embedding(100, 64)
        encoder_layer = nn.TransformerEncoderLayer(d_model=64, nhead=4, dim_feedforward=256, batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=4)
        self.predict = nn.Linear(64, 1)
        
    def forward(self, x, y):
        B, L, _ = x.shape
        x_emb = self.x_enc(x)
        y_emb = self.y_enc(y)
        combined = torch.stack((x_emb, y_emb), dim=2).view(B, L*2, 64)
        if self.use_pos:
            positions = torch.arange(L*2, device=x.device).unsqueeze(0).expand(B, L*2)
            combined = combined + self.pos(positions)
        mask = torch.triu(torch.full((L*2, L*2), float('-inf')), diagonal=1)
        out = self.transformer(combined, mask=mask)
        z_x = out[:, 0::2, :]
        return self.predict(z_x)

def train(use_pos):
    model = EmptyPosTran(use_pos=use_pos)
    opt = optim.Adam(model.parameters(), lr=0.001)
    for i in range(200):
        w = torch.randn(32, 10, 1)
        x = torch.randn(32, 20, 10)
        y = x @ w
        pred = model(x, y)
        loss = nn.MSELoss()(pred, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    print(f"Use pos: {use_pos}, Final loss: {loss.item():.4f}")

train(False)
train(True)
