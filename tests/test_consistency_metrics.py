import unittest
from kaggle_job.train_crop_consistency import validation_score


class ScoreTests(unittest.TestCase):
    # Kiểm tra chỉ số trung bình chia đúng theo ba view.
    def test_three_views_use_three_as_divisor(self):
        self.assertAlmostEqual(validation_score({'tight':{'macro_f1':.9},'context':{'macro_f1':.8},'stress':{'macro_f1':.7}}),.8)

    # Kiểm tra từ chối chỉ số thiếu hoặc không hợp lệ.
    def test_invalid_or_missing_metrics_fail(self):
        for metrics in ({},{'x':{'macro_f1':float('nan')}},{'x':{'macro_f1':1.1}}):
            with self.assertRaises(ValueError):validation_score(metrics)


if __name__=='__main__':unittest.main()
