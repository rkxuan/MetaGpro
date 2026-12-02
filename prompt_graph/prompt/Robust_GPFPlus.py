import torch
from torch_geometric.nn.inits import glorot
import torch.nn.functional as F
from torch_geometric.data import Batch, Data
from torch_geometric.utils import degree


class Robust_GPFPlus(torch.nn.Module):
    def __init__(self, in_channels: int):
        super(Robust_GPFPlus, self).__init__()
        self.in_channels = in_channels
        self.other_pt_list = torch.nn.Parameter(torch.Tensor(20, self.in_channels))
        self.other_pt_a = torch.nn.Linear(self.in_channels, 20)
        self.sim_pt_list = torch.nn.Parameter(torch.Tensor(20, self.in_channels))
        self.sim_pt_a = torch.nn.Linear(self.in_channels, 20)
        self.degree_pt_list = torch.nn.Parameter(torch.Tensor(20, self.in_channels))
        self.degree_pt_a = torch.nn.Linear(self.in_channels, 20)
        self.reset_parameters()
        self.pt_dict = {'sim_pt': 0.4, 'degree_pt': 2, 'other_pt': 'all'}

    def reset_parameters(self):
        glorot(self.sim_pt_list)
        self.sim_pt_a.reset_parameters()
        glorot(self.degree_pt_list)
        self.degree_pt_a.reset_parameters()
        glorot(self.other_pt_list)
        self.other_pt_a.reset_parameters()

    """
    def get_muti_prompt(self, node_use_each_pt_whole_batch, device):
        muti_prompt = []
        overlap_list = []
        for name, param in self.named_parameters():
            if name.startswith('prompt'):
                muti_prompt.append(param)
                node_use_each_pt = node_use_each_pt_whole_batch[name.split('_', 1)[1]]
                node_use_each_pt = torch.tensor(np.concatenate(node_use_each_pt)).to(device)
                overlap_list.append(node_use_each_pt)

        muti_prompt = torch.cat(muti_prompt, dim=0)

        overlap_matrix = torch.eye(len(overlap_list)).to(device)
        for i in range(len(overlap_list)):
            for j in range(i + 1, len(overlap_list)):
                mask = torch.isin(overlap_list[i], overlap_list[j])
                overlap_nodes = overlap_list[i][mask]
                union_nodes = torch.unique(torch.cat((overlap_list[i], overlap_list[j])))
                overlap_matrix[i][j] = len(overlap_nodes) / len(union_nodes)
                overlap_matrix[j][i] = len(overlap_nodes) / len(union_nodes)
        return muti_prompt, overlap_matrix
    """

    def forward(self, graph_batch: Batch, device):
        whole_batch_start_index = 0
        node_use_each_pt_whole_batch = {}
        for pt in self.pt_dict.keys():
            node_use_each_pt_whole_batch[pt] = []
        node_use_each_pt_whole_batch['g_start_index'] = []

        graph_mutiftpt = []
        for g in Batch.to_data_list(graph_batch):
            g_mutiftpt_record = torch.zeros([g.x.shape[0], 3 * self.in_channels]).to(device)

            pt_range_dict = {}
            range_start = 0
            for pt in self.pt_dict.keys():
                pt_range_dict[pt] = [range_start, range_start + self.in_channels]
                range_start += self.in_channels

            if 'sim_pt' in self.pt_dict.keys():
                x = g.x
                edge_index = g.edge_index
                node_use_pt = torch.tensor([]).to(device)

                x_norm = x / torch.sqrt(torch.sum(x * x, dim=1)).unsqueeze(-1)
                e = torch.sum(x_norm[edge_index[0]] * x_norm[edge_index[1]], dim=1).unsqueeze(-1)
                row, col = edge_index
                c = torch.zeros(x_norm.shape[0], 1).to(device)
                c = c.scatter_add_(dim=0, index=col.unsqueeze(1), src=e)
                deg = degree(col, x.size(0), dtype=x.dtype).unsqueeze(-1)
                csim = c / deg
                csim = csim.squeeze()
                node_use_sim_pt = torch.nonzero(csim <= self.pt_dict['sim_pt']).squeeze(-1)

                score = self.sim_pt_a(x[node_use_sim_pt])
                sim_weight = F.softmax(score, dim=1)
                self.prompt_sim_pt = sim_weight.mm(self.sim_pt_list)

                node_use_pt = torch.concat((node_use_pt, node_use_sim_pt))
                if len(node_use_sim_pt) > 0:
                    g_mutiftpt_record[node_use_sim_pt,
                    pt_range_dict['sim_pt'][0]: pt_range_dict['sim_pt'][1]] = self.prompt_sim_pt
                    node_use_sim_pt = node_use_sim_pt + whole_batch_start_index
                    node_use_each_pt_whole_batch['sim_pt'].append(node_use_sim_pt.tolist())

            if 'degree_pt' in self.pt_dict.keys():
                row, col = edge_index
                deg = degree(col, x.size(0), dtype=x.dtype)
                node_use_degree_pt = torch.nonzero(deg <= self.pt_dict['degree_pt']).squeeze(-1)

                score = self.degree_pt_a(x[node_use_degree_pt])
                degree_weight = F.softmax(score, dim=1)
                self.prompt_degree_pt = degree_weight.mm(self.degree_pt_list)

                node_use_pt = torch.concat((node_use_pt, node_use_degree_pt))
                if len(node_use_degree_pt) > 0:
                    g_mutiftpt_record[node_use_degree_pt,
                    pt_range_dict['degree_pt'][0]: pt_range_dict['degree_pt'][1]] = self.prompt_degree_pt
                node_use_degree_pt = node_use_degree_pt + whole_batch_start_index
                node_use_each_pt_whole_batch['degree_pt'].append(node_use_degree_pt.tolist())

            if 'other_pt' in self.pt_dict.keys():
                all_nodes = torch.arange(0, g.num_nodes).to(device)
                all_pt_nodes = torch.unique(node_use_pt)
                mask = ~torch.isin(all_nodes, all_pt_nodes)
                node_use_no_pt = all_nodes[mask]
                if len(node_use_no_pt) > 0:
                    node_use_other_pt = node_use_no_pt
                    score = self.other_pt_a(x[node_use_other_pt])
                    other_weight = F.softmax(score, dim=1)
                    self.prompt_other_pt = other_weight.mm(self.other_pt_list)
                else:
                    node_use_other_pt = torch.tensor([], dtype=node_use_no_pt.dtype).to(device)

                if len(node_use_other_pt) > 0:
                    g_mutiftpt_record[node_use_other_pt,
                    pt_range_dict['other_pt'][0]: pt_range_dict['other_pt'][1]] = self.prompt_other_pt
                node_use_other_pt = node_use_other_pt + whole_batch_start_index
                node_use_each_pt_whole_batch['other_pt'].append(node_use_other_pt.tolist())

            g_mutiftpt_record = g_mutiftpt_record.reshape(g.num_nodes, len(self.pt_dict.keys()), self.in_channels)
            padding = torch.zeros(self.in_channels).to(device)
            wo_padding_mask = torch.all(g_mutiftpt_record != padding, dim=-1, keepdim=True)
            node_prompt_len = wo_padding_mask.sum(1)
            g_mutiftpt_final_output = torch.where(node_prompt_len != 0, g_mutiftpt_record.sum(1) / node_prompt_len,
                                                  padding)

            g.x = g.x + g_mutiftpt_final_output
            edge_index = g.edge_index
            cosine_sim = F.cosine_similarity(g.x[edge_index[0]], g.x[edge_index[1]])
            threshold = 0.0
            keep_edges = cosine_sim >= threshold
            pruned_edge_index = edge_index[:, keep_edges]
            pruned_g_after_pt = Data(x=g.x, edge_index=pruned_edge_index, y=g.y)
            graph_mutiftpt.append(pruned_g_after_pt)
            node_use_each_pt_whole_batch['g_start_index'].append(whole_batch_start_index)
            whole_batch_start_index = whole_batch_start_index + g.num_nodes

        graph_mutiftpt_batch = Batch.from_data_list(graph_mutiftpt)
        return graph_mutiftpt_batch, node_use_each_pt_whole_batch

    def Tune(self, train_loader, gnn, answering, lossfn, opi, device):
        running_loss = 0.
        for batch_id, train_batch in enumerate(train_loader):
            train_batch = train_batch.to(device)
            prompted_graph, node_use_each_pt_whole_batch = self.forward(train_batch, device)
            node_emb, graph_emb = gnn(prompted_graph.x, prompted_graph.edge_index, prompted_graph.batch,
                                      prompt_type='Robust_GPF')
            pre = answering(graph_emb)

            loss_mse = F.mse_loss(node_emb[prompted_graph.edge_index[0]], node_emb[prompted_graph.edge_index[1]])
            loss_pt = 0.
            for pt in [key for key in self.pt_dict.keys() if key != 'other_pt']:
                global_pt_batch = []
                global_no_pt_batch = []
                for i in range(len(node_use_each_pt_whole_batch[pt])):
                    start = node_use_each_pt_whole_batch['g_start_index'][i]
                    end = node_use_each_pt_whole_batch['g_start_index'][i + 1] if i != len(
                        node_use_each_pt_whole_batch[pt]) - 1 else node_emb.shape[0]
                    all_nodes_g = torch.arange(start, end).to(device)
                    mask = ~torch.isin(all_nodes_g, torch.tensor(node_use_each_pt_whole_batch[pt][i]).to(device))
                    node_use_no_pt = all_nodes_g[mask]
                    if len(node_use_no_pt) == 0 or len(node_use_each_pt_whole_batch[pt][i]) == 0:
                        continue
                    local_pt_mean = torch.mean(node_emb[node_use_each_pt_whole_batch[pt][i]], dim=0)
                    local_no_pt_mean = torch.mean(node_emb[node_use_no_pt], dim=0)
                    global_pt_batch.append(local_pt_mean)
                    global_no_pt_batch.append(local_no_pt_mean)

                assert len(global_pt_batch) == len(global_no_pt_batch)
                if len(global_pt_batch) == 0 or len(global_no_pt_batch) == 0:
                    continue
                global_pt_batch = torch.stack(global_pt_batch)
                global_no_pt_batch = torch.stack(global_no_pt_batch)
                loss_pt_kl = torch.nn.KLDivLoss()(F.log_softmax(global_pt_batch / 1.0),
                                                  F.softmax(global_no_pt_batch / 1.0))
                loss_pt += loss_pt_kl

            # muti_prompt, overlap_matrix = self.get_muti_prompt(node_use_each_pt_whole_batch, device)
            # if muti_prompt.shape[0] >= 2:
            #    dot_product = torch.matmul(muti_prompt, muti_prompt.T)
            #    norms = torch.norm(muti_prompt, dim=1)
            #    muti_prompt_matrix = dot_product / (norms[:, None] * norms[None, :])
            #    loss_constraint = torch.norm(muti_prompt_matrix - overlap_matrix)
            # else:
            #    loss_constraint = 0.

            train_loss = lossfn(pre, train_batch.y) + 0.1 * loss_mse + 0.3 * loss_pt
            opi.zero_grad()
            train_loss.backward()
            opi.step()
            running_loss += train_loss.item()
        return running_loss / len(train_loader)