import torch
import torch.nn as nn
from torch.nn import functional as F
from datetime import datetime
import sys

from app.config import *
from app.utils import *


with open("app/resources/input.txt", "r", encoding="utf-8") as file:
    text = file.read()
text = clear_text(text)
chars = sorted(list(set(text)))
vocab_size = len(chars)

# print(f"количество символов в тексте: { len(text) }")
# print(f"количество символов в азбуке: { vocab_size }")
# print(f"азбука: { chars }")
# print()


stoi = { char : i for i, char in enumerate(chars) }
itos = { i : char for i, char in enumerate(chars) }
encode = lambda string: [stoi[char] for char in clear_text(string)]
decode = lambda integers: "".join([itos[index] for index in integers])


data = torch.tensor(encode(text), dtype=torch.long)

data_separator = int(0.9 * len(data))
train_data = data[:data_separator]
val_data = data[data_separator:]


# torch.manual_seed(SEED)


def get_batch(split):
    data = train_data if split == "train" else val_data
    ix = torch.randint(len(data) - BLOCK_SIZE, (BATCH_SIZE, ))
    x = torch.stack([data[i:i+BLOCK_SIZE] for i in ix])
    y = torch.stack([data[i+1:i+BLOCK_SIZE+1] for i in ix])
    return x, y


@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(EVAL_ITERS)
        for key in range(EVAL_ITERS):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[key] = loss.item()
        out[split] = round(float(losses.mean()), ROUNDING)
    model.train()
    return out


class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(N_EMBD, head_size, bias=False)
        self.query = nn.Linear(N_EMBD, head_size, bias=False)
        self.value = nn.Linear(N_EMBD, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(BLOCK_SIZE, BLOCK_SIZE)))

        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)

        wei = q @ k.transpose(-2, -1) * C ** -0.5
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)

        v = self.value(x)
        out = wei @ v
        return out


class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(N_EMBD, N_EMBD)
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x):
        out = torch.cat([head(x) for head in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out
    

class FeedFoward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(DROPOUT),
        )

    def forward(self, x):
        return self.net(x)
    

class Block(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_head, head_size)
        self.ffwd = FeedFoward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


output = None
class NetworkModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, N_EMBD)
        self.position_embedding_table = nn.Embedding(BLOCK_SIZE, N_EMBD)
        self.blocks = nn.Sequential(*[Block(N_EMBD, n_head=N_HEAD) for _ in range(N_LAYER)])
        self.ln_f = nn.LayerNorm(N_EMBD)
        self.lm_head = nn.Linear(N_EMBD, vocab_size)
    
    def forward(self, index, targets=None):
        B, T = index.shape
        tok_emb = self.token_embedding_table(index)
        pos_emb = self.position_embedding_table(torch.arange(T))
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss
    
    def generate(self, index, max_new_tokens):
        global output
        output = ""

        for _ in range(max_new_tokens):
            index_cond = index[:, -BLOCK_SIZE:]
            logits, loss = self(index_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            index_next = torch.multinomial(probs, num_samples=1)
            index = torch.cat((index, index_next), dim=1)

            print(decode([index[0][-1].item()]), end="", flush=True)
            output += decode([index[0][-1].item()])
    
        return index


model = NetworkModel()

model.load_state_dict(torch.load("app/resources/model.pt", weights_only=False, map_location=torch.device('cpu')))
model.eval()

if False:
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    for epoch in range(EPOCHS):
        if epoch % EVAL_INTERVAL == EVAL_INTERVAL - 1:
            losses = estimate_loss()
            print(f"эпоха №{ epoch + 1 }, потери при тренировке: { losses["train"] }, потери при проверке: { losses["val"] }")

        xb, yb = get_batch("train")

        logits, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    torch.save(model.state_dict(), "app/resources/model.pt")
    print()

print()

n_chars = 100
while True:
    command = input("[Илья] ")
    if not command or command == "стоп": break

    print("[Сеть]", end=" ")
    if command.isdigit():
        n_chars = int(command)
        print(f"Количество символов изменено на { n_chars }", end="")
    else:
        if command == "сохранить":
            if not output: print("Что-то пошло не так", end="")
            else:
                with open(f"output/dialogue{ datetime.now().strftime('[%Y-%m-%d][%H-%M-%S]') }.txt", "w", encoding="utf-8") as file:
                    file.write(output)
                print("Диалог сохранён", end="")
        elif command[:14] == "сохранить как ":
            if not output: print("Что-то пошло не так", end="")
            else:
                with open(f"output/{ command[14:] }.txt", "w", encoding="utf-8") as file:
                    file.write(output)
                print(f"Диалог сохранён в файл { command[14:] }.txt", end="")
        else:
            print(clear_text(command), end="")
            try: output = decode(model.generate(index=torch.tensor([encode(clear_text(command))]), max_new_tokens=n_chars)[0].tolist()) # model.generate(index=torch.zeros((1, 1), dtype=torch.long), max_new_tokens=n_chars)[0].tolist()
            except KeyboardInterrupt: pass
    
    print()

sys.exit()
