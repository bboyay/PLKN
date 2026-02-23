import torch
import torch.nn as nn
import configparser
import spdlayers
config = configparser.ConfigParser()
config.read('./config.ini')

nGRU = int(config['DNN.size']['nGRU'])
gru_scale_s = int(config['DNN.size']['gru_scale_s'])
gru_scale_k = int(config['DNN.size']['gru_scale_k'])


class DNN_SKalmanNet_GSS(torch.nn.Module):
    def __init__(self, x_dim: int = 2, y_dim: int = 2):
        super().__init__()
        self.x_dim = x_dim
        self.y_dim = y_dim
        nGRU = 2
        gru_scale_s = 2
        gru_scale_k = 4
        # For NCLT, SyntheticNL (general)
        H1 = (x_dim + y_dim) * (10) * 8
        H2 = (x_dim * y_dim) * 1 * (4)

        # # For Time-Varyling
        # H1 = (x_dim + y_dim) * (5) * 4
        # H2 = (x_dim * y_dim) * 1 * (4)

        self.input_dim_1 = (self.x_dim) * 2 + (self.y_dim) + (self.x_dim * self.y_dim)
        self.input_dim_2 = (self.y_dim) * 2 + (self.y_dim) + (self.x_dim * self.y_dim)

        self.output_dim_1 = (self.x_dim * self.x_dim)
        self.output_dim_2 = (self.y_dim * self.y_dim)

        # input layer {x_k - x_{k-1}}
        self.l1 = nn.Sequential(
            nn.Linear(self.input_dim_1, H1),
            nn.ReLU()
        )

        # GRU
        self.gru_input_dim = H1
        self.gru_hidden_dim = round(gru_scale_s * ((self.x_dim * self.x_dim) + (self.y_dim * self.y_dim)))
        self.gru_n_layer = nGRU
        self.batch_size = 1
        self.seq_len_input = 1

        self.hn1 = torch.randn(self.gru_n_layer, self.batch_size, self.gru_hidden_dim)
        self.hn1_init = self.hn1.detach().clone()
        self.GRU1 = nn.GRU(self.gru_input_dim, self.gru_hidden_dim, self.gru_n_layer)

        # GRU output -> H2 -> Pk
        self.l2 = nn.Sequential(
            nn.Linear(self.gru_hidden_dim, H2),
            nn.ReLU(),
            nn.Linear(H2, self.output_dim_1)
        )

        # input layer {residual}
        self.l3 = nn.Sequential(
            nn.Linear(self.input_dim_2, H1),
            nn.ReLU()
        )

        # GRU
        self.hn2 = torch.randn(self.gru_n_layer, self.batch_size, self.gru_hidden_dim)
        self.hn2_init = self.hn2.detach().clone()
        self.GRU2 = nn.GRU(self.gru_input_dim, self.gru_hidden_dim, self.gru_n_layer)

        # GRU output -> H2 -> Sk
        self.l4 = nn.Sequential(
            nn.Linear(self.gru_hidden_dim, H2),
            nn.ReLU(),
            nn.Linear(H2, self.output_dim_2)
        )

    def initialize_hidden(self):
        self.hn1 = self.hn1_init.detach().clone()
        self.hn2 = self.hn2_init.detach().clone()

    def forward(self, state_inno, observation_inno, diff_state, diff_obs, linearization_error, Jacobian):
        input1 = torch.cat((state_inno, diff_state, linearization_error, Jacobian), axis=0).reshape(-1)
        input2 = torch.cat((observation_inno, diff_obs, linearization_error, Jacobian), axis=0).reshape(-1)

        l1_out = self.l1(input1)
        GRU_in = torch.zeros(self.seq_len_input, self.batch_size, self.gru_input_dim)
        GRU_in[0, 0, :] = l1_out
        GRU_out, self.hn1 = self.GRU1(GRU_in, self.hn1)
        l2_out = self.l2(GRU_out)
        Pk = l2_out.reshape((self.x_dim, self.x_dim))

        l3_out = self.l3(input2)
        GRU_in = torch.zeros(self.seq_len_input, self.batch_size, self.gru_input_dim)
        GRU_in[0, 0, :] = l3_out
        GRU_out, self.hn2 = self.GRU2(GRU_in, self.hn2)
        l4_out = self.l4(GRU_out)
        Sk = l4_out.reshape((self.y_dim, self.y_dim))

        return (Pk, Sk)


class DNN_KalmanNet_GSS(torch.nn.Module):
    def __init__(self, x_dim: int = 2, y_dim: int = 2):
        super().__init__()
        self.x_dim = x_dim
        self.y_dim = y_dim
        nGRU = 2
        gru_scale_s = 2
        gru_scale_k = 4
        # For NCLT, SyntheticNL (general)
        # H1 = (x_dim + y_dim) * (10) * 8
        # H2 = (x_dim * y_dim) * 1 * (4)

        # # For Time-Varyling
        H1 = (x_dim + y_dim) * (10) * 8
        H2 = (x_dim * y_dim) * 1 * (4)

        self.input_dim_1 = 18

        self.output_dim_1 = self.x_dim
        self.output_dim_2 = self.y_dim*y_dim
        self.output_dim_2 = self.x_dim*self.x_dim
        # input layer {x_k - x_{k-1}}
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

            nn.Linear(H2, 6)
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
    def forward(self, state_inno, diff_state,Q):
        input1 = torch.cat((state_inno,diff_state,Q), dim=0).reshape(-1)
        # input1 = state_inno.reshape(-1)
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


class KNet_architecture_v2(torch.nn.Module):
    def __init__(self, x_dim: int = 2, y_dim: int = 2):
        super().__init__()
        self.x_dim = x_dim
        self.y_dim = y_dim
        H1 = (x_dim + y_dim) * (10) * 8
        H2 = (x_dim * y_dim) * 1 * (4)
        nGRU = 2
        gru_scale_s = 2
        gru_scale_k = 4
        self.input_dim = (self.x_dim * 2) + (self.y_dim * 2)
        self.output_dim = self.x_dim * self.y_dim

        # input layer
        self.l1 = nn.Sequential(
            nn.Linear(self.input_dim, H1),
            nn.ReLU()
        )

        # GRU
        self.gru_input_dim = H1
        self.gru_hidden_dim = gru_scale_k * ((self.x_dim * self.x_dim) + (self.y_dim * self.y_dim))
        self.gru_n_layer = nGRU
        self.batch_size = 1
        self.seq_len_input = 1

        self.hn = torch.randn(self.gru_n_layer, self.batch_size, self.gru_hidden_dim)
        self.hn_init = self.hn.detach().clone()
        self.GRU = nn.GRU(self.gru_input_dim, self.gru_hidden_dim, self.gru_n_layer)

        # GRU output -> H2 -> kalman gain
        self.l2 = nn.Sequential(
            nn.Linear(self.gru_hidden_dim, H2),
            nn.ReLU(),
            nn.Linear(H2, self.output_dim)
        )

    def initialize_hidden(self):
        self.hn = self.hn_init.detach().clone()

    def forward(self, state_inno, observation_inno, diff_state, diff_obs):
        input = torch.cat((state_inno, observation_inno, diff_state, diff_obs), axis=0).reshape(-1)
        l1_out = self.l1(input)
        GRU_in = torch.zeros(self.seq_len_input, self.batch_size, self.gru_input_dim)
        GRU_in[0, 0, :] = l1_out
        GRU_out, self.hn = self.GRU(GRU_in, self.hn)
        l2_out = self.l2(GRU_out)

        kalman_gain = torch.reshape(l2_out, (self.x_dim, self.y_dim))

        return (kalman_gain)

class DNN_CKN(torch.nn.Module):
    def __init__(self, x_dim: int = 2, y_dim: int = 2):
        super().__init__()
        self.x_dim = x_dim
        self.y_dim = y_dim

        # For NCLT, SyntheticNL (general)
        H1 = (x_dim + y_dim) * (10) * 8
        H2 = (x_dim * y_dim) * 1 * (4)

        # # For Time-Varyling
        # H1 = (x_dim + y_dim) * (5) * 4
        # H2 = (x_dim * y_dim) * 1 * (4)
        nGRU = 2
        gru_scale_s = 2
        gru_scale_k = 4
        self.input_dim_1 = (self.x_dim) * 2 + (self.y_dim) + (self.x_dim * self.y_dim)
        self.input_dim_2 = (self.y_dim) * 2 + (self.y_dim) + (self.x_dim * self.y_dim)

        self.output_dim_1 = (self.x_dim * self.x_dim)
        self.output_dim_2 = (self.y_dim * self.y_dim)

        self.in_shape1 = spdlayers.in_shape_from(self.x_dim)
        self.in_shape2 = spdlayers.in_shape_from(self.y_dim)

        # input layer {x_k - x_{k-1}}
        self.l1 = nn.Sequential(
            nn.Linear(self.input_dim_1, H1),
            nn.ReLU()
        )

        # GRU
        self.gru_input_dim = H1
        self.gru_hidden_dim = round(gru_scale_s * ((self.x_dim * self.x_dim) + (self.y_dim * self.y_dim)))
        self.gru_n_layer = nGRU
        self.batch_size = 1
        self.seq_len_input = 1

        self.hn1 = torch.randn(self.gru_n_layer, self.batch_size, self.gru_hidden_dim)
        self.hn1_init = self.hn1.detach().clone()
        self.GRU1 = nn.GRU(self.gru_input_dim, self.gru_hidden_dim, self.gru_n_layer)

        # GRU output -> H2 -> Pk
        self.l2 = nn.Sequential(
            nn.Linear(self.gru_hidden_dim, H2),
            nn.ReLU(),
            nn.Linear(H2, self.in_shape1),
            spdlayers.Cholesky(output_shape=self.x_dim,
                               symmetry='anisotropic',
                               positive='Abs',
                               min_value=1e-8)
        )

        # input layer {residual}
        self.l3 = nn.Sequential(
            nn.Linear(self.input_dim_2, H1),
            nn.ReLU()
        )

        # GRU
        self.hn2 = torch.randn(self.gru_n_layer, self.batch_size, self.gru_hidden_dim)
        self.hn2_init = self.hn2.detach().clone()
        self.GRU2 = nn.GRU(self.gru_input_dim, self.gru_hidden_dim, self.gru_n_layer)

        # GRU output -> H2 -> Sk
        self.l4 = nn.Sequential(
            nn.Linear(self.gru_hidden_dim, H2),
            nn.ReLU(),
            nn.Linear(H2, self.in_shape2),
            spdlayers.Cholesky(output_shape=self.y_dim,
                               symmetry='anisotropic',
                               positive='Abs',
                               min_value=1e-8)
        )

    def initialize_hidden(self):
        self.hn1 = self.hn1_init.detach().clone()
        self.hn2 = self.hn2_init.detach().clone()

    def forward(self, state_inno, observation_inno, diff_state, diff_obs, linearization_error, Jacobian):
        input1 = torch.cat((state_inno, diff_state, linearization_error, Jacobian), axis=0).reshape(-1)
        input2 = torch.cat((observation_inno, diff_obs, linearization_error, Jacobian), axis=0).reshape(-1)

        l1_out = self.l1(input1)
        GRU_in = torch.zeros(self.seq_len_input, self.batch_size, self.gru_input_dim)
        GRU_in[0, 0, :] = l1_out
        GRU_out, self.hn1 = self.GRU1(GRU_in, self.hn1)
        Pk = self.l2(GRU_out)

        # l2_out = self.l2(GRU_out)
        # Pk = l2_out.reshape((self.x_dim, self.x_dim))

        l3_out = self.l3(input2)
        GRU_in = torch.zeros(self.seq_len_input, self.batch_size, self.gru_input_dim)
        GRU_in[0, 0, :] = l3_out
        GRU_out, self.hn2 = self.GRU2(GRU_in, self.hn2)
        Sk = self.l4(GRU_out)

        # l4_out = self.l4(GRU_out)
        # Sk = l4_out.reshape((self.y_dim, self.y_dim))

        Pk = torch.squeeze(Pk, dim=0)
        Sk = torch.squeeze(Sk, dim=0)
        Sk = (Sk + Sk.T) / 2
        Sk = torch.inverse(Sk + 1e-8 * torch.eye(Sk.size(0))) + 1e-8 * torch.eye(Sk.size(0))

        return (Pk, Sk)