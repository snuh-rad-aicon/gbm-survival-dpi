import torch
import torch.nn as nn

from .vision_transformer_layers import PatchMerger


class MultilabelConceptEmbedding(torch.nn.Module):
    def __init__(
            self,
            in_features,
            n_concepts,
            emb_size,
            active_intervention_values=None,
            inactive_intervention_values=None,
            intervention=None,
            training_intervention_prob=0.25,
    ):
        super().__init__()
        self.emb_size = emb_size
        self.intervention = intervention
        self.training_intervention_prob = training_intervention_prob
        if self.training_intervention_prob != 0:
            # register buffer for ones
            ones = torch.ones(1)
            self.register_buffer('ones', ones)
        
        self.concept_context_generator = torch.nn.Sequential(
            PatchMerger(in_dim=in_features, out_dim=n_concepts * emb_size, num_tokens_out=1),
            torch.nn.Linear(n_concepts * emb_size, n_concepts * emb_size),
            torch.nn.LeakyReLU(),
            torch.nn.Linear(n_concepts * emb_size, n_concepts * emb_size),
        )
        self.concept_prob_predictor = torch.nn.Sequential(
            torch.nn.Linear(n_concepts * emb_size, n_concepts * emb_size // 2),
            torch.nn.LeakyReLU(),
            torch.nn.Linear(n_concepts * emb_size // 2, n_concepts),
            torch.nn.Softmax(dim=1),
        )

        # And default values for interventions here
        if active_intervention_values is not None:
            self.active_intervention_values = torch.tensor(
                active_intervention_values
            )
        else:
            self.active_intervention_values = torch.ones(n_concepts)
        if inactive_intervention_values is not None:
            self.inactive_intervention_values = torch.tensor(
                inactive_intervention_values
            )
        else:
            self.inactive_intervention_values = torch.zeros(n_concepts)

    def _after_interventions(
            self,
            prob,
            intervention=None,
            c_true=None,
            train=False,
    ):
        print(prob.shape)
        if train and (self.training_intervention_prob != 0) and (intervention is None):
            # Then we will probabilistically intervene in some concepts
            ones = self.ones.expand(prob.shape[0])
            intervention = torch.bernoulli(ones * self.training_intervention_prob)
        if (c_true is None) or (intervention.sum() == 0):
            return prob
        intervention = intervention.bool().unsqueeze(1)

        print(f"Intervention: {intervention.shape}")
        
        weight = torch.where(
            intervention,
            c_true,
            prob,
        )
        return weight
    
    def forward(self, x, intervention=None, c=None, train=False):
        used_int = intervention
        if used_int is None:
            used_int = self.intervention
        
        context = self.concept_context_generator(x)
        c_pred = self.concept_prob_predictor(context)
        c_weight = self._after_interventions(
            prob=c_pred,
            intervention=used_int,
            c_true=c,
            train=train,
        )
        
        c_emb = context * torch.repeat_interleave(c_weight, context.shape[1] // c_weight.shape[1], dim=1)
        c_emb = c_emb.reshape(-1, context.shape[1] // self.emb_size, self.emb_size).mean(dim=1)
        
        return c_emb, c_pred


class ConceptEmbedding(torch.nn.Module):
    def __init__(
            self,
            in_features,
            n_concepts,
            emb_size,
            active_intervention_values=None,
            inactive_intervention_values=None,
            intervention_idxs=None,
            training_intervention_prob=0.25,
    ):
        super().__init__()
        self.emb_size = emb_size
        self.intervention_idxs = intervention_idxs
        self.training_intervention_prob = training_intervention_prob
        if self.training_intervention_prob != 0:
            self.ones = torch.ones(2)

        self.concept_context_generators = torch.nn.ModuleList()
        for i in range(n_concepts):
            self.concept_context_generators.append(torch.nn.Sequential(
                PatchMerger(in_dim=in_features, out_dim=2 * emb_size, num_tokens_out=1),
                torch.nn.Linear(2 * emb_size, 2 * emb_size),
                torch.nn.LeakyReLU(),
            ))
        self.concept_prob_predictor = torch.nn.Sequential(
            torch.nn.Linear(2 * emb_size, 1),
            torch.nn.Sigmoid(),
        )
        
        # And default values for interventions here
        if active_intervention_values is not None:
            self.active_intervention_values = torch.tensor(
                active_intervention_values
            )
        else:
            self.active_intervention_values = torch.ones(n_concepts)
        if inactive_intervention_values is not None:
            self.inactive_intervention_values = torch.tensor(
                inactive_intervention_values
            )
        else:
            self.inactive_intervention_values = torch.zeros(n_concepts)

    def _after_interventions(
            self,
            prob,
            concept_idx,
            intervention_idxs=False,
            c_true=None,
            train=False,
    ):
        if (c_true is None) or (intervention_idxs is None):
            return prob

        intervention_idxs = intervention_idxs.unsqueeze(1).bool().to(prob.device)
        prob = torch.where(
            intervention_idxs,
            torch.argmax(c_true, dim=-1),
            prob,
        )

        return prob

    def forward(self, x, intervention_idxs=None, c=None, train=False):
        c_emb_list, c_pred_list = [], []
        used_int_idxs = intervention_idxs
        if used_int_idxs is None:
            used_int_idxs = self.intervention_idxs

        if train and (self.training_intervention_prob != 0) and (intervention_idxs is None):
            ones = self.ones.unsqueeze(0).expand(x.shape[0], -1)
            used_int_idxs = torch.bernoulli(ones * self.training_intervention_prob)[:, 0]
            
        for i, context_gen in enumerate(self.concept_context_generators):
            context = context_gen(x)
            c_pred = self.concept_prob_predictor(context)
            c_pred_list.append(c_pred)
            # Time to check for interventions
            c_pred = self._after_interventions(
                prob=c_pred,
                concept_idx=i,
                intervention_idxs=used_int_idxs,
                c_true=c[:, i:i + 1],
                train=train,
            )

            context_pos = context[:, :self.emb_size]
            context_neg = context[:, self.emb_size:]
            c_emb = context_pos * c_pred + context_neg * (1 - c_pred)
            c_emb_list.append(c_emb.unsqueeze(1))

        return torch.cat(c_emb_list, dim=1), torch.cat(c_pred_list, dim=1)
        

class MyConceptEmbedding(torch.nn.Module):
    def __init__(
            self,
            in_features,
            n_concepts,
            emb_size,
            active_intervention_values=None,
            inactive_intervention_values=None,
            intervention_idxs=None,
            training_intervention_prob=0.25,
    ):
        super().__init__()
        self.n_concepts = n_concepts
        self.emb_size = emb_size
        self.intervention_idxs = intervention_idxs
        self.training_intervention_prob = training_intervention_prob
        if self.training_intervention_prob != 0:
            self.ones_emb = torch.ones(1)
            self.ones_pred = torch.ones(n_concepts)

        self.concept_context_generator = torch.nn.Sequential(
            PatchMerger(in_dim=in_features, out_dim=emb_size, num_tokens_out=n_concepts),
            torch.nn.Linear(emb_size, emb_size),
            torch.nn.LeakyReLU(),
            torch.nn.Linear(emb_size, emb_size),
        )
        self.concept_prob_predictor = torch.nn.Sequential(
            torch.nn.Linear(emb_size, emb_size),
            torch.nn.LeakyReLU(),
            torch.nn.Linear(emb_size, 1),
        )
        self.concept_embed = nn.Embedding(n_concepts, emb_size * n_concepts)
        
        # And default values for interventions here
        if active_intervention_values is not None:
            self.active_intervention_values = torch.tensor(
                active_intervention_values
            )
        else:
            self.active_intervention_values = torch.ones(n_concepts)
        if inactive_intervention_values is not None:
            self.inactive_intervention_values = torch.tensor(
                inactive_intervention_values
            )
        else:
            self.inactive_intervention_values = torch.zeros(n_concepts)

    def _after_interventions(
            self,
            prob,
            concept_idx,
            intervention_idxs=False,
            c_true=None,
            train=False,
    ):
        if (c_true is None) or (intervention_idxs is None):
            return prob

        intervention_idxs = intervention_idxs.unsqueeze(1).bool().to(prob.device)
        prob = torch.where(
            intervention_idxs,
            torch.argmax(c_true, dim=-1),
            prob,
        )

        return prob

    def forward(self, x, intervention_idxs=None, c=None, train=False):
        c_emb_list, c_pred_list = [], []

        used_int_emb_idxs = None
        used_int_pred_idxs = None
        if train and (self.training_intervention_prob != 0) and (intervention_idxs is None):
            ones_emb = self.ones_emb.expand(x.shape[0])
            used_int_emb_idxs = torch.bernoulli(ones_emb * self.training_intervention_prob).bool().to(x.device)
            ones_pred = self.ones_pred.expand(x.shape[0], -1)
            used_int_pred_idxs = torch.bernoulli(ones_pred * self.training_intervention_prob).bool().to(x.device)
        if intervention_idxs is not None and used_int_emb_idxs is None and used_int_pred_idxs is None:
            used_int_emb_idxs = intervention_idxs.expand(x.shape[0]).bool().to(x.device)
            used_int_pred_idxs = intervention_idxs.unsqueeze(1).expand(x.shape[0], self.n_concepts).bool().to(x.device)

        context_x = self.concept_context_generator(x)
        
        if c is not None and used_int_emb_idxs is not None and used_int_pred_idxs is not None:
            context_y = self.concept_embed(c).reshape(-1, self.n_concepts, self.emb_size)
            c_emb = torch.where(
                used_int_emb_idxs.unsqueeze(-1).unsqueeze(-1).expand_as(context_y),
                context_y,
                context_x,
            )
            context = torch.where(
                used_int_pred_idxs.unsqueeze(-1).expand_as(context_x),
                context_y,
                context_x,
            )
        else:
            c_emb = context_x
            context = context_x
            
        c_pred = self.concept_prob_predictor(context)
        
        return c_emb, c_pred.squeeze(-1)