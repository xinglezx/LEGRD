
def import_reward_model(args):
    reward_model = None
    if args.rd_method == 'RRD' or args.rd_method == 'RRD_unbiased':
        from reward_model.rrd import RRDRewardDecomposer
        reward_model = RRDRewardDecomposer(args)
        print("RRD reward decomposer is used.")
    elif args.rd_method == 'VIB':
        from reward_model.VIB import IBRewardDecomposer
        reward_model = IBRewardDecomposer(args)
        print("VIB reward decomposer is used.")
    elif args.rd_method == 'RD':
        from reward_model.RD import RDRewardDecomposer
        reward_model = RDRewardDecomposer(args)
        print("RD reward decomposer is used.")

    elif args.rd_method == 'Diaster':
        from reward_model.Diaster import DiasterRewardDecomposer
        reward_model = DiasterRewardDecomposer(args)
        print("Diaster reward decomposer is used.")
    elif args.rd_method == 'LLM_GNN':
        from reward_model.gnn_reward_model import LLMEnhancedGNNRewardModel
        reward_model = LLMEnhancedGNNRewardModel(args)
        print("LLM_GNN reward model is used.")
    elif args.rd_method == 'GNN_RD':
        from reward_model.gnn_based_rd_rrd import GNN_RDRewardDecomposer
        reward_model = GNN_RDRewardDecomposer(args)
        print("GNN_RD reward model is used.")
    elif args.rd_method == 'GNN_RRD' or args.rd_method == 'GNN_RRD_unbiased':
        from reward_model.gnn_based_rd_rrd import GNN_RRDRewardDecomposer
        reward_model = GNN_RRDRewardDecomposer(args)
        print("GNN_RRD reward model is used.")
    else:
        print("No reward decomposer is used.")
    return reward_model