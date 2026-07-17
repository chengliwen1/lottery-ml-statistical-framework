"""非对称损失函数"""
import numpy as np

class AsymmetricLoss:
    @staticmethod
    def p3_loss_matrix():
        return {0: 1.0, 1: 0.85, 2: 0.6, 3: -520.0}

    @staticmethod
    def ssq_loss_matrix():
        prizes = {(6,1):5000000,(6,0):500000,(5,1):3000,(5,0):200,(4,1):200,(4,0):10,(3,1):10,(2,1):5,(1,1):5,(0,1):5}
        loss_map = {}
        for (rm, bm), prize in prizes.items():
            loss_map[(rm, bm)] = -(prize - 2) / 2.0
        for rm in range(7):
            if (rm, 0) not in loss_map:
                loss_map[(rm, 0)] = 1.0
        return loss_map

    @staticmethod
    def compute_p3_loss(actual, predicted):
        matches = sum(1 for a, p in zip(actual, predicted) if a == p)
        return AsymmetricLoss.p3_loss_matrix().get(matches, 1.0)

    @staticmethod
    def compute_ssq_loss(actual_red, actual_blue, pred_red, pred_blue):
        rm = len(set(actual_red) & set(pred_red))
        bm = 1 if actual_blue == pred_blue else 0
        return AsymmetricLoss.ssq_loss_matrix().get((rm, bm), 1.0)
