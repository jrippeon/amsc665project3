import torch
import torch.nn as nn
from torch.nn.functional import cross_entropy, softmax
import config

# adapted from nanogpt and the ardrej karpathy youtube video
# I retyped it in the hopes that I would eventually understand what's going on


class MLP(nn.Module):
    def __init__(self, cfg : config.ModelConfig):
        super().__init__()
        self.net= nn.Sequential(
            nn.Linear(cfg.n_embed, 4 * cfg.n_embed, bias=cfg.bias),
            nn.GELU(),
            nn.Linear(4 * cfg.n_embed, cfg.n_embed, bias=cfg.bias),
            nn.Dropout(cfg.dropout)
        )
    def forward(self, x):
        return self.net(x)




class CausalSelfAttention(nn.Module):
    def __init__(self, cfg : config.ModelConfig):
        super().__init__()
        assert cfg.n_embed % cfg.n_heads == 0, 'embedding dimension must be divisible by number of heads'
        # query, key, value maps
        self.wq= nn.Linear(cfg.n_embed, cfg.n_embed, bias=cfg.bias)
        self.wk= nn.Linear(cfg.n_embed, cfg.n_embed, bias=cfg.bias)
        self.wv= nn.Linear(cfg.n_embed, cfg.n_embed, bias=cfg.bias)
        self.attn_dropout= nn.Dropout(cfg.dropout)
        self.n_heads= cfg.n_heads
        # I think the point of the .view() is just for broadcasting reasons
        self.register_buffer('mask', torch.tril(torch.ones(cfg.block_size, cfg.block_size))
                                     .view(1, 1, cfg.block_size, cfg.block_size))
        self.proj= nn.Linear(cfg.n_embed, cfg.n_embed, bias=cfg.bias)
        self.proj_dropout= nn.Dropout(cfg.dropout)

    def forward(self, x):
        # C is the embedding dimension
        B, T, C= x.size()
        q= self.wq(x) # (B, T, n_embed)
        k= self.wk(x) #       ''
        v= self.wv(x) #       ''

        # split the vectors up amongst the heads
        #                  (B, T, nh, hs) 
        q= q.view(B, T, self.n_heads, C // self.n_heads).transpose(1, 2) # (B, nh, T, hs)
        k= k.view(B, T, self.n_heads, C // self.n_heads).transpose(1, 2) # (B, nh, T, hs)
        v= v.view(B, T, self.n_heads, C // self.n_heads).transpose(1, 2) # (B, nh, T, hs)

        att= (q @ k.transpose(-2, -1)) * k.size(-1)**-0.5
        att= att.masked_fill(self.mask[:, :, :T, :T] == 0, float('-inf'))
        att= softmax(att, dim=-1)
        att= self.attn_dropout(att)
        y= att @ v
        # glue together and combine the outputs of the attention heads
        y= y.transpose(1,2).contiguous().view(B, T, C)
        y= self.proj_dropout(self.proj(y))
        return y
        





class Block(nn.Module):
    def __init__(self, cfg : config.ModelConfig):
        super().__init__()
        self.sa= CausalSelfAttention(cfg)
        self.ff= MLP(cfg)
        self.ln1= nn.LayerNorm(cfg.n_embed)
        self.ln2= nn.LayerNorm(cfg.n_embed)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ff(self.ln2(x)) 
        return x




        
class GPT(nn.Module):

    def __init__(self, model_cfg : config.ModelConfig):
        super().__init__()



        self.block_size= model_cfg.block_size

        self.token_embedding_table= nn.Embedding(model_cfg.vocab_size, model_cfg.n_embed)
        self.position_embedding_table= nn.Embedding(model_cfg.block_size, model_cfg.n_embed)
        self.blocks= nn.Sequential(*[Block(model_cfg) for _ in range(model_cfg.n_layers)])
        # output
        self.ln_f= nn.LayerNorm(model_cfg.n_embed)
        self.lm_head= nn.Linear(model_cfg.n_embed, model_cfg.vocab_size)

        # I just copied this directly, no idea what it does 
        self.apply(self._init_weights)

    # thanks mr karpathy
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T= idx.shape
        tok_emb= self.token_embedding_table(idx)
        pos_emb= self.position_embedding_table(torch.arange(T, device=idx.device)) 
        x= tok_emb + pos_emb
        x= self.blocks(x)
        x= self.ln_f(x)
        logits= self.lm_head(x)

        # if we provided targets, return a loss
        if targets is None:
            loss= None
        else:
            B, T, C= logits.shape
            logits= logits.view(B*T, C)
            targets= targets.view(B*T)
            loss= cross_entropy(logits, targets)

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            # truncate to block size
            idx_cond= idx[:, -self.block_size:]
            logits, loss= self(idx_cond)
            # get the last timestep
            logits= logits[:, -1, :]
            probs= softmax(logits, dim=-1)
            idx_next= torch.multinomial(probs, num_samples=1)
            idx= torch.cat((idx, idx_next), dim=1)
        return idx