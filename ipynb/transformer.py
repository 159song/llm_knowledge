from dataclasses import dataclass
import torch
from torch import nn
import math
import torch.nn.functional as F
from transformers import BertTokenizer


@dataclass
class TransformerConfig:
    vocab_size: int = 30522
    d_model: int = 512
    n_head: int = 8
    n_layers: int = 6
    block_size: int = 512
    hidden_dim: int = 2048
    drop_prob: float = 0.1
    layer_norm_eps: float = 1e-12


class TokenEmbedding(nn.Embedding):
    def __init__(self, vocab_size: int = 30522, d_model: int = 512):
        super().__init__(num_embeddings=vocab_size, embedding_dim=d_model)


class PositionalEncoding(nn.Module):
    def __init__(self, block_size: int = 512, d_model: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(block_size, d_model)
        position = torch.arange(0, block_size).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor):
        seq_len = x.size(1)
        x = x + self.pe[:, :seq_len]
        return self.dropout(x)


class TransformerEmbedding(nn.Module):
    def __init__(
        self,
        vocab_size: int = 30522,
        d_model: int = 512,
        block_size: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.emb = TokenEmbedding(vocab_size=vocab_size, d_model=d_model)
        self.pos_emb = PositionalEncoding(
            block_size=block_size, d_model=d_model, dropout=dropout
        )
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x: torch.Tensor):
        x = self.emb(x)
        x = self.pos_emb(x)
        return self.dropout(x)


class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        d_model: int = 512,
        n_head: int = 8,
        dropout: float = 0.1,
        is_causal: bool = False,
    ):
        super().__init__()
        assert d_model % n_head == 0, "d_model must be divisible by n_head"
        self.d_model = d_model
        self.n_head = n_head
        self.d_tensor = d_model // n_head
        self.is_causal = is_causal
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_out = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def split_heads(self, x: torch.Tensor):
        bs, seq_len, _ = x.shape
        return x.view(bs, seq_len, self.n_head, self.d_tensor).transpose(1, 2)

    def concat_heads(self, x: torch.Tensor):
        bs, _, seq_len, _ = x.shape
        return x.transpose(1, 2).contiguous().view(bs, seq_len, self.d_model)

    def attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: torch.Tensor = None,
    ):
        score = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_tensor)
        if self.is_causal:
            causal_mask = (
                torch.tril(torch.ones(q.size(-2), k.size(-2), device=q.device))
                .unsqueeze(0)
                .unsqueeze(0)
            )
            score = score.masked_fill(causal_mask == 0, float("-inf"))
        if mask is not None:
            score = score.masked_fill(mask == 0, float("-inf"))
        attn_weights = F.softmax(score, dim=-1)
        attn_weights = self.dropout(attn_weights)
        return torch.matmul(attn_weights, v)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        mask: torch.Tensor = None,
    ):
        q, k, v = self.w_q(q), self.w_k(k), self.w_v(v)
        q, k, v = self.split_heads(q), self.split_heads(k), self.split_heads(v)
        attn = self.attention(q, k, v, mask)
        attn = self.concat_heads(attn)
        return self.dropout(self.w_out(attn))


class LayerNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-12):
        super().__init__()
        self.norm = nn.LayerNorm(d_model, eps=eps)

    def forward(self, x: torch.Tensor):
        return self.norm(x)


class MLP(nn.Module):
    def __init__(
        self,
        d_model: int,
        hidden_dim: int,
        drop_prob: float = 0.1,
        layer_norm_eps: float = 1e-12,
    ):
        super().__init__()
        self.linear_input = nn.Linear(d_model, hidden_dim)
        self.linear_output = nn.Linear(hidden_dim, d_model)
        self.dropout = nn.Dropout(p=drop_prob)
        self.norm = nn.LayerNorm(d_model, eps=layer_norm_eps)

    def forward(self, x: torch.Tensor):
        residual = x
        x = F.gelu(self.linear_input(x))
        x = self.linear_output(x)
        x = self.dropout(x)
        return self.norm(residual + x)


class EncoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_head: int,
        hidden_dim: int,
        drop_prob: float,
        layer_norm_eps: float,
        is_causal: bool = False,
    ):
        super().__init__()
        self.attn = MultiHeadAttention(
            d_model=d_model, n_head=n_head, dropout=drop_prob, is_causal=is_causal
        )
        self.attn_norm = LayerNorm(d_model, eps=layer_norm_eps)
        self.attn_dropout = nn.Dropout(p=drop_prob)
        self.mlp = MLP(
            d_model=d_model,
            hidden_dim=hidden_dim,
            drop_prob=drop_prob,
            layer_norm_eps=layer_norm_eps,
        )

    def forward(self, x: torch.Tensor):
        attn_out = self.attn(x, x, x)
        x = self.attn_norm(x + self.attn_dropout(attn_out))
        return self.mlp(x)


class Encoder(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_head: int,
        hidden_dim: int,
        drop_prob: float,
        layer_norm_eps: float,
        n_layers: int,
        is_causal: bool = False,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                EncoderLayer(
                    d_model, n_head, hidden_dim, drop_prob, layer_norm_eps, is_causal
                )
                for _ in range(n_layers)
            ]
        )
        self.norm = LayerNorm(d_model, eps=layer_norm_eps)

    def forward(self, x: torch.Tensor):
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


class DecoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_head: int,
        hidden_dim: int,
        drop_prob: float,
        layer_norm_eps: float,
    ):
        super().__init__()
        self.self_attn = MultiHeadAttention(
            d_model=d_model, n_head=n_head, dropout=drop_prob, is_causal=True
        )
        self.self_norm = LayerNorm(d_model, eps=layer_norm_eps)
        self.self_dropout = nn.Dropout(p=drop_prob)

        self.cross_attn = MultiHeadAttention(
            d_model=d_model, n_head=n_head, dropout=drop_prob, is_causal=False
        )
        self.cross_norm = LayerNorm(d_model, eps=layer_norm_eps)
        self.cross_dropout = nn.Dropout(p=drop_prob)

        self.mlp = MLP(
            d_model=d_model,
            hidden_dim=hidden_dim,
            drop_prob=drop_prob,
            layer_norm_eps=layer_norm_eps,
        )

    def forward(self, x: torch.Tensor, enc_out: torch.Tensor):
        # Self-Attention(自注意力, Self-Attention)
        attn_out = self.self_attn(x, x, x)
        x = self.self_norm(x + self.self_dropout(attn_out))
        # Cross-Attention(交叉注意力, Cross-Attention)
        cross_out = self.cross_attn(enc_out, enc_out, x)
        x = self.cross_norm(x + self.cross_dropout(cross_out))
        # Feed-Forward(前馈网络, Feed-Forward Network)
        return self.mlp(x)


class Decoder(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_head: int,
        hidden_dim: int,
        drop_prob: float,
        layer_norm_eps: float,
        n_layers: int,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                DecoderLayer(d_model, n_head, hidden_dim, drop_prob, layer_norm_eps)
                for _ in range(n_layers)
            ]
        )
        self.norm = LayerNorm(d_model, eps=layer_norm_eps)

    def forward(self, x: torch.Tensor, enc_out: torch.Tensor):
        for layer in self.layers:
            x = layer(x, enc_out)
        return self.norm(x)


class Transformer(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = PositionalEncoding(
            block_size=cfg.block_size, d_model=cfg.d_model, dropout=cfg.drop_prob
        )
        self.dropout = nn.Dropout(p=cfg.drop_prob)
        self.encoder = Encoder(
            d_model=cfg.d_model,
            n_head=cfg.n_head,
            hidden_dim=cfg.hidden_dim,
            drop_prob=cfg.drop_prob,
            layer_norm_eps=cfg.layer_norm_eps,
            n_layers=cfg.n_layers,
            is_causal=False,
        )
        self.decoder = Decoder(
            d_model=cfg.d_model,
            n_head=cfg.n_head,
            hidden_dim=cfg.hidden_dim,
            drop_prob=cfg.drop_prob,
            layer_norm_eps=cfg.layer_norm_eps,
            n_layers=cfg.n_layers,
        )
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        emb = self.emb(idx)  # [B, T] -> [B, T, D]
        pos = self.pos_emb(emb)
        x = self.dropout(emb + pos)

        enc_out = self.encoder(x)
        dec_out = self.decoder(x, enc_out)

        logits = self.lm_head(dec_out)  # [B, T, V]

        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1
            )
        else:
            # 推理时仅返回最后一个位置的 logits
            logits = logits[:, [-1], :]
            loss = None
        return logits, loss


# === 主函数：使用 BertTokenizer 处理输入 ===
def main():
    # 1. 加载 tokenizer 并获取词表大小
    tokenizer = BertTokenizer.from_pretrained("bert-base-chinese")

    # 2. 配置模型参数 (使用 Bert 词表大小)
    cfg = TransformerConfig(
        vocab_size=tokenizer.vocab_size,  # 30522
        d_model=512,
        n_head=8,
        n_layers=2,  # 小模型便于测试
        block_size=128,
        hidden_dim=1024,
        drop_prob=0.1,
    )

    # 3. 初始化模型
    model = Transformer(cfg)
    model.train()

    # 4. 文本编码 (训练样本)
    text = "汉堡怎么制作"
    inputs_token = tokenizer(
        text,
        return_tensors="pt",
        max_length=cfg.block_size,
        truncation=True,
        padding="max_length",  # 填充到 block_size
    )

    input_ids = inputs_token["input_ids"]  # [1, block_size]

    # 5. 构造 targets (因果语言建模：预测下一个 token)
    # targets 是 input_ids 右移一位，末尾用 -1 忽略
    targets = input_ids.clone()
    targets[:, :-1] = input_ids[:, 1:]
    targets[:, -1] = -1  # 最后一个位置无监督信号

    # 6. 前向传播 (训练)
    logits, loss = model(input_ids, targets)
    print(f"训练 - logits 形状: {logits.shape}, loss: {loss.item():.4f}")

    # 7. 推理示例 (生成下一个 token)
    model.eval()
    with torch.no_grad():
        logits_gen, _ = model(input_ids, targets=None)  # [1, 1, vocab_size]
        next_token_id = torch.argmax(logits_gen, dim=-1).item()
        next_token = tokenizer.decode([next_token_id], skip_special_tokens=True)
        print(f"输入: {text}")
        print(f"预测下一个 token: '{next_token}' (id={next_token_id})")
    result = generate(cfg, model, tokenizer, "汉堡怎么制作")
    print(result)


@torch.no_grad()
def generate(
    cfg: TransformerConfig,
    model: Transformer,
    tokenizer: BertTokenizer,
    prompt: str,
):
    model.eval()
    # 编码 prompt
    inputs = tokenizer(
        prompt, return_tensors="pt", max_length=cfg.block_size, truncation=True
    )
    input_ids = inputs["input_ids"]  # [1, T]

    for _ in range(cfg.block_size - input_ids.size(1)):
        logits, _ = model(input_ids, targets=None)  # [1, 1, V]
        next_id = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)  # [1, 1]
        input_ids = torch.cat([input_ids, next_id], dim=1)
        if next_id.item() in [tokenizer.sep_token_id, tokenizer.eos_token_id]:
            break

    return tokenizer.decode(input_ids[0], skip_special_tokens=True)


if __name__ == "__main__":
    main()
