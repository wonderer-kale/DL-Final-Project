python script/make_comparison_panels.py \
  --root-dir /home/yswang/dlp/DL-Final-Project/release \
  --scene sear_steak \
  --gs-mode start_gs \
  --exp-a-dir /home/yswang/dlp/DL-Final-Project/logs/igs/test/baseline \
  --exp-b-dir /home/yswang/dlp/DL-Final-Project/logs/igs/test/best_refine \
  --exp-a-label baseline \
  --exp-b-label best_refine \
  --output-dir /home/yswang/dlp/DL-Final-Project/comp_eval/steak_compare_baseline_vs_best_refine \
  --make-video