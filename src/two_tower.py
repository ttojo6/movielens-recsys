"""Two-Tower 모델: 유저 타워 / 아이템 타워가 각각 임베딩을 만들고 내적으로 선호도 계산.

- 유저 타워: user_id 임베딩 + 나이/직업 임베딩 + 성별 → MLP
- 아이템 타워: item_id 임베딩 + 장르 멀티핫 + 연도 → MLP
순수 ID(MF)에 콘텐츠 피처를 결합한 하이브리드 형태.
"""
import torch
import torch.nn as nn


class TwoTower(nn.Module):
    def __init__(self, n_users, n_items, n_age, n_occ, n_genres, emb=64):
        super().__init__()
        self.user_id = nn.Embedding(n_users, emb)
        self.age = nn.Embedding(n_age, 8)
        self.occ = nn.Embedding(n_occ, 8)
        self.user_mlp = nn.Sequential(
            nn.Linear(emb + 8 + 8 + 1, emb), nn.ReLU(), nn.Linear(emb, emb)
        )
        self.item_id = nn.Embedding(n_items, emb)
        self.item_mlp = nn.Sequential(
            nn.Linear(emb + n_genres + 1, emb), nn.ReLU(), nn.Linear(emb, emb)
        )

    def user_vec(self, u, gender, age, occ):
        x = torch.cat(
            [self.user_id(u), self.age(age), self.occ(occ), gender.unsqueeze(1)], dim=1
        )
        return self.user_mlp(x)

    def item_vec(self, i, genres, year):
        x = torch.cat([self.item_id(i), genres, year.unsqueeze(1)], dim=1)
        return self.item_mlp(x)

    def bpr_loss(self, uv, pos_iv, neg_iv):
        pos = (uv * pos_iv).sum(1)
        neg = (uv * neg_iv).sum(1)
        return -torch.log(torch.sigmoid(pos - neg) + 1e-9).mean()
