import torch
import torch.nn as nn
import configparser

config = configparser.ConfigParser()
config.read('./config.ini')

nGRU = 2
gru_scale_s = 2
gru_scale_k = 4
class TransitionModel(nn.Module):
    def __init__(self, x_dim: int = 2, y_dim: int = 2):
        super().__init__()
        self.x_dim = x_dim
        self.y_dim = y_dim


        H1 = (x_dim + y_dim) * (10) * 8
        H2 = (x_dim * y_dim) * 1 * (4)

        self.input_dim_1 = self.x_dim * 2
        self.input_dim_1=12
        self.output_dim_1 = self.x_dim
        self.output_dim_2 = self.x_dim * self.x_dim
        self.output_dim_2=6
        # =====================================================
        # 均值网络（Pk）
        # =====================================================
        self.l1_mu = nn.Sequential(
            nn.Linear(self.input_dim_1, H1),
            nn.ReLU()
        )

        self.gru_hidden_dim_mu = round(
            gru_scale_s * (self.x_dim * self.x_dim)
        )
        self.gru_n_layer = nGRU

        self.hn_mu = torch.randn(self.gru_n_layer, 1, self.gru_hidden_dim_mu)
        self.hn_mu_init = self.hn_mu.detach().clone()

        self.GRU_mu = nn.GRU(H1, self.gru_hidden_dim_mu, self.gru_n_layer)

        self.l2_mu = nn.Sequential(
            nn.Linear(self.gru_hidden_dim_mu, H2),
            nn.ReLU(),

            nn.Linear(H2, self.output_dim_1)
        )

        # =====================================================
        # 协方差网络（Pk0）
        # =====================================================
        self.l1_cov = nn.Sequential(
            nn.Linear(self.input_dim_1, H1),
            nn.ReLU()
        )

        self.gru_hidden_dim_cov = round(
            gru_scale_s * (self.x_dim * self.x_dim)
        )

        self.hn_cov = torch.randn(self.gru_n_layer, 1, self.gru_hidden_dim_cov)
        self.hn_cov_init = self.hn_cov.detach().clone()

        self.GRU_cov = nn.GRU(H1, self.gru_hidden_dim_cov, self.gru_n_layer)

        self.l2_cov = nn.Sequential(
            nn.Linear(self.gru_hidden_dim_cov, H2),
            nn.ReLU(),

            nn.Linear(H2, self.x_dim)
        )
        self.alpha_net = nn.Sequential(
            nn.Linear(self.gru_hidden_dim_cov, self.x_dim),
            nn.Sigmoid()
        )
        self.softplus = nn.Softplus()
        self.batch_size = 1
        self.seq_len_input = 1

    # =====================================================
    # hidden state 初始化
    # =====================================================
    def initialize_hidden(self):
        self.hn_mu = self.hn_mu_init.detach().clone()
        self.hn_cov = self.hn_cov_init.detach().clone()

    # =====================================================
    # forward
    # =====================================================
    def forward(self, state_inno, diff_state,a,b):
        input1 = torch.cat((state_inno,diff_state), dim=0).reshape(-1)
        #input1 = state_inno.reshape(-1)
        # ================== 均值 ==================
        l1_mu_out = self.l1_mu(input1)
        GRU_in_mu = l1_mu_out.view(1, 1, -1)
        GRU_out_mu, self.hn_mu = self.GRU_mu(GRU_in_mu, self.hn_mu)
        mu_feat = GRU_out_mu.flatten()
        Pk = self.l2_mu(mu_feat).view(self.x_dim, 1)

        # ================== 协方差 ==================
        l1_cov_out = self.l1_cov(input1)
        GRU_in_cov = l1_cov_out.view(1, 1, -1)
        GRU_out_cov, self.hn_cov = self.GRU_cov(GRU_in_cov, self.hn_cov)
        cov_feat = GRU_out_cov.flatten()
        cov_feat_proj = self.l2_cov(cov_feat)  # (output_dim_2,)

        cov_diag = self.softplus(cov_feat_proj)
        Pk0 = torch.diag(cov_diag)
        return Pk, Pk0
        





