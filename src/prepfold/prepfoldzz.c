#include "prepfoldzz.h"
#include "cdflib.h"
#include "struchzz.h"
#include <ctype.h>
#include <float.h>
#include <getopt.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>


#define RAWDATA 1

static char *dup_optarg(const char *value) {
  char *copy = strdup(value != NULL ? value : "");
  if (copy == NULL) {
    perror("strdup");
    exit(EXIT_FAILURE);
  }
  return copy;
}

static void replace_optarg(char **target, const char *value) {
  char *copy = dup_optarg(value);
  free(*target);
  *target = copy;
}

static int parse_matrix9(const char *text, double matrix[9]) {
  const char *ptr = text;
  char *endptr = NULL;
  int ii;

  for (ii = 0; ii < 9; ii++) {
    while (*ptr == ' ' || *ptr == '\t' || *ptr == ',')
      ptr++;
    if (*ptr == '\0')
      return 0;
    matrix[ii] = strtod(ptr, &endptr);
    if (endptr == ptr)
      return 0;
    ptr = endptr;
    while (*ptr == ' ' || *ptr == '\t')
      ptr++;
    if (ii < 8) {
      if (*ptr != ',')
        return 0;
      ptr++;
    }
  }
  while (*ptr == ' ' || *ptr == '\t')
    ptr++;
  return *ptr == '\0';
}

static double *read_subint_time_edges(const char *filename, int npart) {
  int count = 0;
  double extra = 0.0;
  double *edges = gen_dvect(npart + 1);
  FILE *fh = fopen(filename, "r");
  if (fh == NULL) {
    fprintf(stderr, "Error: Could not open --subint-times file %s\n", filename);
    exit(EXIT_FAILURE);
  }

  while (count < npart + 1 && fscanf(fh, "%lf", &edges[count]) == 1)
    count++;
  if (count != npart + 1 || fscanf(fh, "%lf", &extra) == 1) {
    fprintf(stderr, "Error: --subint-times %s must contain exactly %d values\n",
            filename, npart + 1);
    fclose(fh);
    exit(EXIT_FAILURE);
  }

  fclose(fh);
  for (int i = 0; i < count; ++i) {
    if (!isfinite(edges[i]) || edges[i] < 0.0 || (i > 0 && edges[i] <= edges[i-1])) {
      fprintf(stderr, "Error: subint time edges must be finite and strictly increasing\n");
      exit(EXIT_FAILURE);
    }
  }
  return edges;
}

static void render_saved_pfd(char *pfd, const char *subint_times, plotflags *flags,
                             int ps_only, int screening_stats, double dm_offset,
                             int signed_dm_trials) {
  prepfoldinfo search = {0};
  load_plot_pfd(&search, pfd);
  // Use the path passed to the renderer, even if the PFD was moved.
  free(search.pgdev);
  size_t device_length = strlen(pfd) + sizeof(".ps/CPS");
  search.pgdev = malloc(device_length);
  if (!search.pgdev) { perror("Allocating plot path"); exit(EXIT_FAILURE); }
  snprintf(search.pgdev, device_length, "%s.ps/CPS", pfd);
  if (*subint_times) {
    search.parttimes = read_subint_time_edges(subint_times, search.npart);
    search.parttimes_len = search.npart + 1;
  }
  search.dm_display_offset = dm_offset;
  search.signed_dm_trials = signed_dm_trials;
  prepfold_plot(&search, flags, 0, NULL, ps_only, screening_stats);
  delete_prepfoldinfo(&search);
  free(search.filenm);
  free(search.candnm);
  free(search.telescope);
}


int main(int argc, char *argv[]) {
  double f = 0.0, fd = 0.0, fdd = 0.0, foldf = 0.0, foldfd = 0.0, foldfdd = 0.0;
  double *obsf = NULL, *parttimes = NULL, *subint_time_edges = NULL;
  double dtmp;
  char *plotfilenm = NULL, *outfilenm = NULL;
  long ii = 0, reads_per_part = 0;
  int info;
  foldstats beststats;
  prepfoldinfo search = {0};
  plotflags pflags = {0};
  search.parttimes = NULL;
  search.parttimes_len = 0;

  int opt;
  int proflen = 0, npart = 0, nsub = 0;
  double cand_f = 0.0, tepoch = 0.0, dm = 0.0, cand_p = 0;
  double bepoch = 0.0;
  char *candnm = dup_optarg("");
  char *file_name = dup_optarg("");
  char *stats_filename = dup_optarg("");
  char *rawdata_filename = dup_optarg("");
  char *subint_times_filename = dup_optarg("");
  double T_val = 0;
  long long N_val = 0;
  double dt_val = 0;
  int numchan_val = 0;
  double chan_wid_val = 0;
  int Bary = 0;
  char rastr[32] = "00:00:00.0000";
  char decstr[32] = "+00:00:00.0000";
  double p_bary = 0.0;
  double pd_bary = 0.0;
  double pdd_bary = 0.0;
  double lofreq_val = 1000.0;
  double pd_topo = 0.0;  // 站心 P-dot (s/s)
  double pdd_topo = 0.0; // 站心 P-dotdot (s/s^2)
  double avgvoverc = 0.0;
  char *telescope_name = dup_optarg("Unknown");
  int nosearch = 0;
  int fine = 0;
  int coarse = 0;
  int ndmfact = 3;
  int dmstep = 2;
  int npfact = 2;
  int pstep = 2;
  int pdstep = 4;
  double topo_to_bary_matrix[9] = {0.0};
  int have_topo_to_bary_matrix = 0;
  int noplot = 0;
  int exposure_stats = 0;
  int ps_only = 0;
  int screening_stats = 0;
  int nopdsearch = 0;
  char *render_pfd = NULL;
  double dm_display_offset = 0.0;
  int have_dm_display_offset = 0;

  // 定义长选项
	  static struct option long_options[] = {
	      {"pdt", required_argument, 0, 1001},  // P-dot topo
	      {"pddt", required_argument, 0, 1002}, // P-dotdot topo
	      {"pdb", required_argument, 0, 1003},  // P-dot bary
	      {"pddb", required_argument, 0, 1004}, // P-dotdot bary
	      {"telescope", required_argument, 0, 1005}, // Telescope name
	      {"dmsearch", no_argument, 0, 2001},   // Enable DM search
	      {"nosearch", no_argument, 0, 2002},   // Disable DM/P/P-dot search
		      {"fine", no_argument, 0, 2003},       // Use PRESTO fine search parameters
		      {"ndmfact", required_argument, 0, 2004}, // Override DM display/search factor
			      {"coarse", no_argument, 0, 2005},     // Use PRESTO coarse search parameters
			      {"topo-to-bary-matrix", required_argument, 0, 2006},
			      {"avgvoverc", required_argument, 0, 2007},
			      {"subint-times", required_argument, 0, 2008},
		      {"noplot", no_argument, 0, 2009},
              {"dm-display-offset", required_argument, 0, 2010},
              {"ps-only", no_argument, 0, 2011},
              {"screening-stats", no_argument, 0, 2012},
              {"render-pfd", required_argument, 0, 2013},
              {"nonnegative-dm-plot", no_argument, 0, 2014},
              {"relative-dm-plot", no_argument, 0, 2015},
              {"search-dm-plot", required_argument, 0, 2016},
              {"inverse-search-dm-plot", required_argument, 0, 2017},
              {"nopdsearch", no_argument, 0, 2018},
              {"short-review", no_argument, 0, 2019},
              {"exposure-stats", no_argument, 0, 2020},
              {"offpulse-chi2", no_argument, 0, 2021},
			      {0, 0, 0, 0}};
  int do_dm_search = 0; // 默认禁用 DM 搜索

  int option_index = 0;
  while ((opt = getopt_long(argc, argv,
	    "n:p:l:P:c:t:d:f:F:S:R:T:N:D:C:W:B:E:r:e:X:Y:Z:L:A:",
	                            long_options, &option_index)) != -1) {
    switch (opt) {
    case 'n': // 解析 nsub
      nsub = atoi(optarg);
      break;
    case 'p': // 解析 npart
      npart = atoi(optarg);
      break;
    case 'l': // 解析 proflen
      proflen = atoi(optarg);
      break;
    case 'P': // 解析 cand_p
      cand_p = atof(optarg);
      break;
    case 'c': // 解析 candnm
      replace_optarg(&candnm, optarg);
      break;
    case 't': // 解析 tepoch
      tepoch = atof(optarg);
      break;
    case 'd': // 解析 DM
      dm = atof(optarg);
      break;
    case 'f': // 解析 cand_f
      cand_f = atof(optarg);
      break;
    case 'F': // 解析 file_name
      replace_optarg(&file_name, optarg);
      break;
    case 'S': // 解析 stats_filename
      replace_optarg(&stats_filename, optarg);
      break;
    case 'R': // 解析 rawdata_filename
      replace_optarg(&rawdata_filename, optarg);
      break;
    // 新增的参数解析
    case 'T': // 解析 T 值
      T_val = atof(optarg);
      break;
    case 'N': // 解析 N 值
      N_val = atoll(optarg);
      break;
    case 'D': // 解析 dt 值
      dt_val = atof(optarg);
      break;
    case 'C': // 解析 numchan 值
      numchan_val = atoi(optarg);
      break;
    case 'W': // 解析 chan_wid 值
      chan_wid_val = atof(optarg);
      break;
    case 'B': // 解析 B 值
      Bary = atoi(optarg);
      break;
    case 'E': // 解析 barycentric epoch
      bepoch = atof(optarg);
      break;
    case 'r': // 解析 RA字符串
      strncpy(rastr, optarg, sizeof(rastr) - 1);
      rastr[sizeof(rastr) - 1] = '\0';
      break;
    case 'e': // 解析 DEC字符串
      strncpy(decstr, optarg, sizeof(decstr) - 1);
      decstr[sizeof(decstr) - 1] = '\0';
      break;
    case 'X': // 解析质心周期
      p_bary = atof(optarg);
      break;
    case 'Y': // 解析质心pdot
      pd_bary = atof(optarg);
      break;
    case 'Z': // 解析质心pddot
      pdd_bary = atof(optarg);
      break;
	    case 'L': // 解析最低频率 lofreq
	      lofreq_val = atof(optarg);
	      break;
	    case 'A': // 解析望远镜名称
	      replace_optarg(&telescope_name, optarg);
	      break;
	    case 1001: // --pdt 站心 P-dot
	      pd_topo = atof(optarg);
	      break;
    case 1002: // --pddt 站心 P-dotdot
      pdd_topo = atof(optarg);
      break;
    case 1003: // --pdb 质心 P-dot
      pd_bary = atof(optarg);
      break;
	    case 1004: // --pddb 质心 P-dotdot
	      pdd_bary = atof(optarg);
	      break;
	    case 1005: // --telescope 望远镜名称
	      replace_optarg(&telescope_name, optarg);
	      break;
	    case 2001: // --dmsearch 启用 DM 搜索
	      do_dm_search = 1;
	      break;
	    case 2002: // --nosearch 禁用搜索，固定使用输入参数
	      nosearch = 1;
	      do_dm_search = 0;
	      break;
	    case 2003: // --fine 使用 PRESTO fine 参数
	      fine = 1;
	      break;
	    case 2004: // --ndmfact 覆盖 DM 搜索/显示范围因子
	      ndmfact = atoi(optarg);
	      if (ndmfact < 1) {
	        fprintf(stderr, "Error: --ndmfact must be >= 1\n");
	        exit(EXIT_FAILURE);
	      }
	      break;
		    case 2005: // --coarse 使用 PRESTO coarse 参数
		      coarse = 1;
		      break;
			    case 2006: // --topo-to-bary-matrix 3x3 row-major matrix
			      if (!parse_matrix9(optarg, topo_to_bary_matrix)) {
			        fprintf(stderr, "Error: --topo-to-bary-matrix requires 9 comma-separated numbers\n");
			        exit(EXIT_FAILURE);
			      }
			      have_topo_to_bary_matrix = 1;
			      break;
			    case 2007: // --avgvoverc 平均站心径向速度(v/c)
			      avgvoverc = atof(optarg);
			      break;
			    case 2010:
      dm_display_offset = atof(optarg);
      have_dm_display_offset = 1;
      break;
    case 2009:
      noplot = 1;
      break;
    case 2011:
      ps_only = 1;
      break;
    case 2012:
      screening_stats = 1;
      break;
    case 2013:
      render_pfd = optarg;
      break;
    case 2014:
      pflags.dm_plot_mode = DM_PLOT_NONNEGATIVE;
      break;
    case 2015:
      pflags.dm_plot_mode = DM_PLOT_RELATIVE;
      break;
    case 2016:
    case 2017:
      pflags.dm_plot_mode = opt == 2016 ? DM_PLOT_SEARCH : DM_PLOT_INVERSE_SEARCH;
      pflags.search_dm = atof(optarg);
      break;
    case 2018:
      nopdsearch = 1;
      break;
    case 2019:
      pflags.short_review = 1;
      break;
    case 2020:
      exposure_stats = 1;
      break;
    case 2021:
      pflags.offpulse_chi2 = 1;
      break;
    case 2008: // --subint-times
			      replace_optarg(&subint_times_filename, optarg);
			      break;
	    default:
      fprintf(
          stderr,
          "Usage: %s [-n nsub] [-p npart] [-l proflen] [-P cand_p] [-c candnm] "
          "[-t tepoch] [-d dm] [-f cand_f] [-F file_name] [-S stats_filename] "
	          "[-R rawdata_filename] [-T T_value] [-N N_value] [-D dt_value] [-C "
	          "numchan] [-W chan_wid] [-B Bary] [-E bary_epoch] [-r RA] [-e DEC] "
			          "[-X P_bary] [-Y Pd_bary] [-Z Pdd_bary] [-L lofreq] [-A telescope] [--pdt Pd_topo] "
			          "[--pddt Pdd_topo] [--pdb Pd_bary] [--pddb Pdd_bary] "
			          "[--topo-to-bary-matrix M] [--avgvoverc V] [--subint-times FILE] "
			          "[--dmsearch] [--nosearch] [--nopdsearch] [--fine] [--coarse] [--ndmfact N] [--dm-display-offset DM]\n"
                  "       --exposure-stats  Preserve exposure-corrected statistics from -S\n"
                  "       %s --render-pfd PFD [--subint-times FILE] [--dm-display-offset DM] "
                  "[--nosearch] [--screening-stats] [--ps-only]\n"
                  "       Plot options: [--offpulse-chi2] [--short-review] [--nonnegative-dm-plot | --relative-dm-plot | "
                  "--search-dm-plot DM | --inverse-search-dm-plot DM]\n",
		          argv[0], argv[0]);
	      exit(EXIT_FAILURE);
    }
  }

  pflags.nosearch = nosearch;
  if (render_pfd) {
    render_saved_pfd(render_pfd, subint_times_filename, &pflags, ps_only,
                     screening_stats, dm_display_offset, have_dm_display_offset);
    free(candnm);
    free(file_name);
    free(stats_filename);
    free(rawdata_filename);
    free(subint_times_filename);
    free(telescope_name);
    return 0;
  }

  if (nsub < 1 || npart < 1 || proflen < 2 || numchan_val < nsub ||
      numchan_val % nsub != 0 || N_val < 1 || !isfinite(dt_val) || dt_val <= 0.0 ||
      !isfinite(T_val) || T_val <= 0.0 || !isfinite(cand_p) || cand_p <= 0.0 ||
      !isfinite(dm) || (!have_dm_display_offset && dm < 0.0) ||
      !isfinite(dm_display_offset) || !isfinite(tepoch) || !isfinite(pd_topo) ||
      !isfinite(pdd_topo) || !isfinite(lofreq_val) || lofreq_val <= 0.0 ||
      !isfinite(chan_wid_val) || chan_wid_val <= 0.0 ||
      file_name[0] == '\0' || stats_filename[0] == '\0' || rawdata_filename[0] == '\0') {
    fprintf(stderr, "Error: invalid fold dimensions, time/period/DM or input paths\n");
    return EXIT_FAILURE;
  }
  if (fabs(T_val - (double)N_val * dt_val) > fmax(dt_val, 1e-6 * T_val)) {
    fprintf(stderr, "Error: -T must agree with -N times -D\n");
    return EXIT_FAILURE;
  }

  if (fine) {
    ndmfact = 1;
    dmstep = 1;
    npfact = 1;
    pstep = 1;
    pdstep = 2;
  }
  if (coarse) {
    npfact = 4;
    if (pstep == 1)
      pstep = 2;
    else
      pstep = 3;
    if (pdstep == 2)
      pdstep = 4;
    else
      pdstep = 6;
  }
  if (nosearch) {
    do_dm_search = 0;
  }

  /* Ensure folding frequency and period are consistent */
  if (cand_p > 0.0) {
    double f_from_p = 1.0 / cand_p;
    if (cand_f <= 0.0 ||
        (fabs(cand_f - f_from_p) / f_from_p) > 1.0e-7) {
      cand_f = f_from_p;
    }
  }

  /*初始化，常数值*/
  double T = T_val;
  const int bary_mode = (Bary != 0);
  search.nsub = nsub, search.npart = npart, search.proflen = proflen,
  search.dm = dm, search.tepoch = tepoch, search.topo.p1 = cand_p;
  search.dm_display_offset = dm_display_offset;
  search.signed_dm_trials = have_dm_display_offset;
  search.dt = dt_val, search.numchan = numchan_val;
  search.candnm = candnm, search.foldf = cand_f, search.fold.p1 = cand_f,
  search.rootnm = file_name, search.filenm = file_name;

  // 从站心周期导数计算站心频率导数 (GPU kernel 使用这些值进行折叠)
  // fd = -pd / p^2, fdd = 2*pd^2/p^3 - pdd/p^2
  double fd_topo_calc = (cand_p > 0.0) ? (-pd_topo / (cand_p * cand_p)) : 0.0;
  double fdd_topo_calc =
    (cand_p > 0.0) ? (2.0 * pd_topo * pd_topo / (cand_p * cand_p * cand_p) -
                      pdd_topo / (cand_p * cand_p))
                    : 0.0;

  // 设置折叠使用的频率导数 (这些值反映 GPU kernel 实际使用的参数)
  search.foldfd = fd_topo_calc;
  search.foldfdd = fdd_topo_calc;
  search.fold.p2 = fd_topo_calc; // fold 结构中的 p2 实际存储频率导数
  search.fold.p3 = fdd_topo_calc;
  // 关键修复: fold.pow 始终为 0.0，表示折叠使用站心参数
  // 这与 prepfold.c
  // 保持一致：只有当数据本身是质心化的(idata.bary=true)时才设为1.0 我们的 GPU
  // kernel 使用站心参数折叠，所以 fold.pow 必须为 0.0 这样 prepfold_plot.c
  // 会使用 topo.p1/p2/p3 进行相位校正计算
  search.fold.pow = 0.0;
	  search.telescope = telescope_name;
  search.bepoch = bepoch;
  search.endT = 1;
  search.avgvoverc = avgvoverc;
  // 设置站心 P-dot 和 P-dotdot（从命令行参数传入）
  // topo.pow = 0 表示使用站心参数进行绘图（与 prepfold 默认行为一致）
  search.topo.pow = 0.0;
  search.topo.p2 = pd_topo;
  search.topo.p3 = pdd_topo;

  // 设置质心参数（仅用于显示，不影响折叠或绘图相位计算）
  // bary.pow = 0 表示不使用质心参数进行绘图相位计算
  // 这与 prepfold.c 非质心数据的默认行为一致
  if (bary_mode && p_bary > 0.0) {
    search.bary.p1 = p_bary;
    search.bary.p2 = pd_bary;  // 从 -Y 或 --pdb 传入
    search.bary.p3 = pdd_bary; // 从 -Z 或 --pddb 传入
    search.bary.pow = 0.0;     // 关键修复: 设为 0.0，与 topo/fold.pow 保持一致
  } else {
    search.bary.pow = 0.0;
    search.bary.p1 = 0.0;
    search.bary.p2 = 0.0;
    search.bary.p3 = 0.0;
  }

  search.orb.p = 0.000000, search.orb.e = 0.000000, search.orb.x = 0.000000,
  search.orb.w = 0.000000;
  search.orb.t = 0.000000, search.orb.pd = 0.000000, search.orb.wd = 0.000000,
  search.startT = 0;

  // 设置RA/DEC
  if (strlen(rastr) > 0 && strcmp(rastr, "Unknown") != 0) {
    strncpy(search.rastr, rastr, 15);
    search.rastr[15] = '\0';
  } else {
    strcpy(search.rastr, "00:00:00.0000");
  }

  if (strlen(decstr) > 0 && strcmp(decstr, "Unknown") != 0) {
    strncpy(search.decstr, decstr, 15);
    search.decstr[15] = '\0';
  } else {
    strcpy(search.decstr, "+00:00:00.0000");
  }

  search.lofreq = lofreq_val;
  search.chan_wid = chan_wid_val; // 关键修复：设置频道宽度
  search.ndmfact = ndmfact, search.npfact = npfact, search.pstep = pstep,
  search.pdstep = pdstep;
  search.dmstep = dmstep, obsf = gen_dvect(search.numchan), obsf[0] = lofreq_val;
  search.polycofileP = 0;
  search.topoP = bary_mode ? 0 : 1;
  if (bary_mode && search.bepoch == 0.0 && search.tepoch != 0.0)
    search.bepoch = search.tepoch;

  // // DEBUG: 打印频率参数
  // printf("\n=== DEBUG: Frequency Parameters ===\n");
  // printf("lofreq_val = %.6f MHz\n", lofreq_val);
  // printf("chan_wid_val = %.6f MHz\n", chan_wid_val);
  // printf("numchan_val = %d\n", numchan_val);
  // printf("Calculated hifreq = %.6f MHz\n",
  //        lofreq_val + (numchan_val - 1) * chan_wid_val);
  // printf("===================================\n\n");


  {
    int slen;
    slen = strlen(search.rootnm) + strlen(search.candnm) + 6;
    outfilenm = (char *)calloc(slen, sizeof(char));
    sprintf(outfilenm, "%s_%s.pfd", search.rootnm, search.candnm);
    plotfilenm = (char *)calloc(slen + 3, sizeof(char));
    sprintf(plotfilenm, "%s_%s.pfd.ps", search.rootnm, search.candnm);
    search.pgdev = (char *)calloc(slen + 7, sizeof(char));
    sprintf(search.pgdev, "%s/CPS", plotfilenm);
  }

  printf("Folding a %s candidate.\n\n", search.candnm);
  printf("Output data file is '%s'.\n", outfilenm);
  printf("Output plot file is '%s'.\n", plotfilenm);
  printf("Best profile is in  '%s.bestprof'.\n", outfilenm);

  {
    int numtrials, totpdelay;
    int good_idm = 0, good_ip = 0, good_ipd = 0, good_ipdd = 0;
    double dphase, po, pdo, pddo;
    double *currentprof, *fdots, *fdotdots = NULL, proftime = 0.0;
    foldstats currentstats;

    numtrials = 2 * search.npfact * search.proflen + 1;
    /* If we really don't need to search for the pulsations, */
    /* Don't make us search (and display) a huge p/pd plane  */
    if (nosearch && search.proflen > 100)
      numtrials = 201;
    /* Initialize a bunch of variables */
    search.numperiods = numtrials;
    search.periods = gen_dvect(numtrials);
    search.pdots = gen_dvect(numtrials);
    fdots = gen_dvect(numtrials);
    fdotdots = gen_dvect(numtrials);
    search.numpdots = numtrials;
    currentprof = gen_dvect(search.proflen);
    initialize_foldstats(&beststats);
    parttimes = gen_dvect(search.npart);
    if (subint_times_filename[0] != '\0') {
      subint_time_edges = read_subint_time_edges(subint_times_filename, search.npart);
      search.parttimes = subint_time_edges;
      search.parttimes_len = search.npart + 1;
      T = search.parttimes[search.npart] - search.parttimes[0];
    } else {
      /* Imported profiles already define npart; no raw 1024-record truncation. */
      proftime = T / search.npart;
      reads_per_part = 1;
    }

    good_ip = (numtrials - 1) / 2;
    good_ipd = (numtrials - 1) / 2;

    /* Convert the folding freqs and derivs to periods */
    switch_f_and_p(search.foldf, search.foldfd, search.foldfdd, &po, &pdo,
                   &pddo);

    /* Our P and P-dot steps are the changes that cause the pulse      */
    /* to be delayed a number of bins between the first and last time. */
    dphase = po / search.proflen;
    for (ii = 0; ii < numtrials; ii++) {
      totpdelay = ii - (numtrials - 1) / 2;
      dtmp = (double)(totpdelay * search.pstep) / search.proflen;
      search.periods[ii] = 1.0 / (search.foldf + dtmp / T);
      dtmp = (double)(totpdelay * search.pdstep) / search.proflen;
      fdots[ii] = phasedelay2fdot(dtmp, T);
      search.pdots[ii] = switch_pfdot(search.foldf, search.foldfd + fdots[ii]);
      fdotdots[ii] = phasedelay2fdotdot(dtmp, T);
    }

    { /* Do the optimization */
      for (ii = 0; ii < search.npart; ii++)
        parttimes[ii] = (search.parttimes != NULL)
                            ? search.parttimes[ii]
                            : ii * reads_per_part * proftime;
      int numdmtrials = 1, numpdds = 1, lodmnum = 0;
      long long totnumtrials;
      int idm, ip, ipd, ipdd, bestidm = 0, bestip = 0, bestipd = 0,
                              bestipdd = 0;
      int dm_loop_start = 0, dm_loop_end = 1;
      int do_period_search = !nosearch;
      int do_pdot_search = !nosearch && !nopdsearch;
      long long dm_trial_count = 1, period_trial_count = 1, pdot_trial_count = 1;
      double lodm = 0.0, ddm = 0.0;

      search.stats =
          (foldstats *)malloc(sizeof(foldstats) * search.nsub * search.npart);

      /* 读取 stats 文件 - 二进制格式 */
      FILE *file1 = fopen(stats_filename, "rb"); // "rb" 表示二进制读取
      if (!file1) {
        fprintf(stderr, "Error: Could not open file %s for reading.\n",
                stats_filename);
        return 1;
      }

      int total_stats = search.nsub * search.npart;
      for (int i = 0; i < total_stats; i++) {
        // 读取7个double值的二进制数据
        double stats_data[7];
        size_t elements_read = fread(stats_data, sizeof(double), 7, file1);

        if (elements_read != 7) {
          fprintf(stderr, "Error: Failed to read binary data for index %d\n",
                  i);
          fclose(file1);
          return EXIT_FAILURE;
        }
        for (int field = 0; field < 7; ++field) {
          if (!isfinite(stats_data[field])) {
            fprintf(stderr, "Error: non-finite statistics at index %d\n", i);
            fclose(file1);
            return EXIT_FAILURE;
          }
        }

        // 将读取的数据赋值给结构体
        search.stats[i].numdata = stats_data[0];
        search.stats[i].data_avg = stats_data[1];
        search.stats[i].data_var = stats_data[2];
        search.stats[i].numprof = stats_data[3];
        search.stats[i].prof_avg = stats_data[4];
        search.stats[i].prof_var = stats_data[5];
        search.stats[i].redchi = stats_data[6];
      }

      if (fgetc(file1) != EOF) {
        fprintf(stderr, "Error: excess statistics data\n");
        fclose(file1);
        return EXIT_FAILURE;
      }
      fclose(file1);
      /* printf("Binary data loaded from %s successfully.\n", stats_filename);
       */

      foldstats *ddstats = search.stats;

      /* 读取 profiles 文件 - 二进制格式 */
      size_t total_size = (size_t)search.nsub * search.npart * search.proflen;
      search.rawfolds = gen_dvect(total_size);

      FILE *file = fopen(rawdata_filename, "rb"); // "rb" 表示二进制读取
      if (!file) {
        fprintf(stderr, "Error: Could not open file %s for reading.\n",
                rawdata_filename);
        return 1;
      }

      // 一次性读取所有二进制数据
      size_t elements_read =
          fread(search.rawfolds, sizeof(double), total_size, file);
      if (elements_read != total_size) {
        fprintf(stderr,
                "Error: Could not read all data from binary file. Expected "
                "%zu, got %zu.\n",
                total_size, elements_read);
        fclose(file);
        return 1;
      }

      if (fgetc(file) != EOF) {
        fprintf(stderr, "Error: excess profile data\n");
        fclose(file);
        return EXIT_FAILURE;
      }
      fclose(file);
      for (size_t i = 0; i < total_size; ++i) {
        if (!isfinite(search.rawfolds[i])) {
          fprintf(stderr, "Error: non-finite profile data\n");
          return EXIT_FAILURE;
        }
      }
      /* printf("Binary data loaded from %s successfully.\n", rawdata_filename);
       */

      // Legacy imports use uniform exposure. pulsar_fold supplies the
      // normalized profile mean, noise variance and per-row chi-square.
      if (!exposure_stats) {
        const double profbinwidth = 1.0 / search.proflen;
        for (int row = 0; row < total_stats; ++row) {
          foldstats *stat = &search.stats[row];
          const double *profile = search.rawfolds + (size_t)row * search.proflen;
          double sum = 0.0;
          for (int bin = 0; bin < search.proflen; ++bin)
            sum += profile[bin];
          stat->prof_avg = sum / search.proflen;
          stat->prof_var = stat->data_var * stat->numdata * profbinwidth;

          double chi = 0.0;
          for (int bin = 0; bin < search.proflen; ++bin) {
            const double diff = profile[bin] - stat->prof_avg;
            chi += diff * diff;
          }
          stat->redchi = stat->prof_var > 0.0 && search.proflen > 1
            ? chi / (stat->prof_var * (search.proflen - 1)) : 0.0;
        }
        printf("  Recalculated stats for %d parts x %d subbands\n", search.npart, search.nsub);
      }

      // /* 添加调试信息 */
      // printf("  DEBUG: First part stats:\n");
      // printf("    numdata = %.2f\n", search.stats[0].numdata);
      // printf("    data_avg = %.6f\n", search.stats[0].data_avg);
      // printf("    data_var = %.6f\n", search.stats[0].data_var);
      // printf("    prof_avg = %.6f\n", search.stats[0].prof_avg);
      // printf("    prof_var = %.6f\n", search.stats[0].prof_var);
      // printf("    redchi = %.6f\n", search.stats[0].redchi);

      double *delays, *pd_delays, *pdd_delays, *ddprofs = search.rawfolds;
      delays = gen_dvect(search.npart);
      pd_delays = gen_dvect(search.npart);
      pdd_delays = gen_dvect(search.npart);

      /* Only allocate new ddprofs/ddstats when doing DM searches with multiple
       * subbands */
      /* FIX: Added condition check to match foldzz.c/prepfold_plot.c behavior
       */
      if (search.nsub > 1) {
        ddprofs = gen_dvect(search.npart * search.proflen);
        ddstats = (foldstats *)malloc(search.npart * sizeof(foldstats));
      }
      if (search.nsub > 1) {
        numdmtrials = 2 * search.ndmfact * search.proflen + 1;
	
        /* Our DM step is the change in DM that would cause the pulse   */
        /* to be delayed a number of phasebins at the lowest frequency. */
	
        ddm = dm_from_delay(dphase * search.dmstep, obsf[0]);
        /* Apply PRESTO's lower bound when using unsigned DM coordinates. */
	
        lodm = search.dm - (numdmtrials - 1) / 2 * ddm;
	
        good_idm = (numdmtrials - 1) / 2;
	
        if (lodm < 0.0 && !search.signed_dm_trials) {
          lodm = 0.0;
          /* Find the closest DM to the requested DM */
	
          double mindmerr = 1000.0, dmerr, trialdm;
          for (idm = 0; idm < numdmtrials; idm++) { /* Loop over DMs */
            trialdm = lodm + idm * ddm;
            dmerr = fabs(trialdm - search.dm);
            if (dmerr < mindmerr) {
              good_idm = idm;
              mindmerr = dmerr;
            }
          }
        }
	
        search.numdms = numdmtrials;
        search.dms = gen_dvect(numdmtrials);
        for (idm = 0; idm < numdmtrials; idm++)
          search.dms[idm] = lodm + idm * ddm;
	
        if (!do_dm_search)
          search.dms[good_idm] = search.dm;

        /* Full DM search - start from index 0 */
        lodmnum = 0;
        if (do_dm_search)
          printf("  DM search enabled: searching %d DMs from %.4f to %.4f (step "
                 "%.4f)\n",
                 numdmtrials, search.dms[0], search.dms[numdmtrials - 1], ddm);
        else if (nosearch)
          printf("  nosearch enabled: using fixed DM = %.4f; PFD grid has %d DMs "
                 "from %.4f to %.4f (step %.4f)\n",
                 search.dm, numdmtrials, search.dms[0],
                 search.dms[numdmtrials - 1], ddm);
        else
          printf("  DM search disabled: using fixed DM = %.4f; PFD grid has %d DMs "
                 "from %.4f to %.4f (step %.4f)\n",
                 search.dm, numdmtrials, search.dms[0],
                 search.dms[numdmtrials - 1], ddm);
      } else {
        /* No DM searches - use exactly the input DM as the only trial. */
        numdmtrials = 1;
        search.numdms = 1;
        search.dms = gen_dvect(1);
        search.dms[0] = search.dm;
        good_idm = 0;
        lodmnum = 0;
        if (nosearch)
          printf("  nosearch enabled: using fixed DM = %.4f\n", search.dm);
        else
          printf("  DM search disabled: using fixed DM = %.4f\n", search.dm);
      }

      /* Skip searching over all the DMs if we know that we're */
      /* only going to look at one of them.                    */
      /* The total number of search trials */
      dm_loop_start = do_dm_search ? lodmnum : good_idm;
      dm_loop_end = do_dm_search ? numdmtrials : good_idm + 1;
      dm_trial_count = (long long)(dm_loop_end - dm_loop_start);
      period_trial_count = do_period_search ? (long long)numtrials : 1l;
      pdot_trial_count = do_pdot_search ? (long long)numtrials : 1l;
      totnumtrials = dm_trial_count * period_trial_count * pdot_trial_count *
                     1l;  /* 不做 pdd 搜索 */
      printf("  Searching %lld DMs, %lld periods, and %lld p-dots...\n",
             dm_trial_count, period_trial_count, pdot_trial_count);
      if (totnumtrials > 1) {
        printf("     (%lld total trials)\n", totnumtrials);
      }

      for (idm = dm_loop_start; idm < dm_loop_end; idm++) { /* Loop over DMs */
        /* Only combine subbands if nsub > 1 (FIX: match foldzz.c behavior) */
        if (search.nsub > 1) {
          if (do_dm_search)
            good_idm = idm;
          correct_subbands_for_DM(search.dms[idm], &search, ddprofs, ddstats);
        }

        for (ipdd = 0; ipdd < numpdds; ipdd++) {

          /* Loop over pdds */
          for (ii = 0; ii < search.npart; ii++)
            pdd_delays[ii] =
                0 ? fdotdot2phasedelay(fdotdots[ipdd], parttimes[ii])
                  : 0.0;

          for (ipd = 0; ipd < numtrials; ipd++) { /* Loop over the pds */

            if (do_pdot_search)
              good_ipd = ipd;
            else if (ipd != good_ipd)
              continue;
            dtmp = switch_pfdot(po, search.pdots[ipd]) - search.fold.p2;
            for (ii = 0; ii < search.npart; ii++)
              pd_delays[ii] = pdd_delays[ii] + fdot2phasedelay(dtmp, parttimes[ii]);

            for (ip = 0; ip < numtrials; ip++) {
              if (do_period_search)
                good_ip = ip;
              else if (ip != good_ip)
                continue;
              /* Match the plot correction at the actual folded subint times. */
              dtmp = 1.0 / search.periods[ip] - search.fold.p1;
              for (ii = 0; ii < search.npart; ii++)
                delays[ii] = (pd_delays[ii] + dtmp * parttimes[ii]) * search.proflen;

              /* Combine the profiles usingthe above computed delays */
              combine_profs(ddprofs, ddstats, search.npart, search.proflen,
                            delays, currentprof, &currentstats);

              /* If this is the best profile or if it is the specific */
              /* profile that we are looking for, save it.            */
              if (idm == good_idm && ipdd == good_ipdd && ipd == good_ipd &&
                  ip == good_ip) {
                /* Equivalent bin alignments can differ by rounding from GPU
                   atomics or a rotation of the combined profile. Keep the
                   first trial when their scores are indistinguishable. */
                const double score_scale = fmax(fabs(currentstats.redchi),
                                                fabs(beststats.redchi));
                const double score_tolerance = 128.0 * DBL_EPSILON * score_scale;
                if (nosearch ||
                    currentstats.redchi - beststats.redchi > score_tolerance) {
                  bestidm = idm;
                  bestipdd = ipdd;
                  bestipd = ipd;
                  bestip = ip;
                  beststats = currentstats;
                }
              }
            }
          }
        }
      }

      /* Convert the indices of the folds into p, pd, pdd and DM values */

      search.bestdm = search.dms[bestidm];

      const double best_period = search.periods[bestip];
      const double best_pdot = search.pdots[bestipd];

      /*
       * Match PRESTO prepfold.c for topocentric data: after the period/pdot
       * search, the best trial values must replace the folding-center values.
       * This applies in --bary mode too because bary input has already been
       * converted to topocentric folding parameters before the search.
       */
      search.topo.p1 = best_period;
      search.topo.p2 = best_pdot;
      /*
       * prepfoldzz currently disables pdd search in the loop above, so keep the
       * converted/input pdd center instead of overwriting it with a fake 0.
       */
      search.topo.p3 = pdd_topo;

      if (bary_mode && have_topo_to_bary_matrix) {
        double topo_f, topo_fd, topo_fdd;
        double bary_f, bary_fd, bary_fdd;
        switch_f_and_p(search.topo.p1, search.topo.p2, search.topo.p3,
                       &topo_f, &topo_fd, &topo_fdd);
        bary_f = topo_to_bary_matrix[0] * topo_f +
                 topo_to_bary_matrix[1] * topo_fd +
                 topo_to_bary_matrix[2] * topo_fdd;
        bary_fd = topo_to_bary_matrix[3] * topo_f +
                  topo_to_bary_matrix[4] * topo_fd +
                  topo_to_bary_matrix[5] * topo_fdd;
        bary_fdd = topo_to_bary_matrix[6] * topo_f +
                   topo_to_bary_matrix[7] * topo_fd +
                   topo_to_bary_matrix[8] * topo_fdd;
        if (bary_f != 0.0) {
          switch_f_and_p(bary_f, bary_fd, bary_fdd, &search.bary.p1,
                         &search.bary.p2, &search.bary.p3);
        }
      }

      vect_free(delays);
      vect_free(pd_delays);
      vect_free(pdd_delays);
      /* Only free ddprofs/ddstats if they were separately allocated for nsub >
       * 1 */
      if (search.nsub > 1) {
        vect_free(ddprofs);
        free(ddstats);
      }
    }
    vect_free(currentprof);
    vect_free(fdots);
    vect_free(fdotdots);
  }
  printf("Maximum reduced chi-squared found  =  %-.5f\n", beststats.redchi);
  if (search.nsub > 1) {
    if (pflags.dm_plot_mode >= DM_PLOT_SEARCH)
      printf("Search DM   (pc cm^-3)  =  %.12g\n", pflags.search_dm);
    else
      printf("Best DM     (pc cm^-3)  =  %-.4f\n", search.bestdm + search.dm_display_offset);
  }

  /*
   *   Write the raw prepfoldinfo structure
   */

  write_prepfoldinfo(&search, outfilenm);

  /*
   *   Plot our results
   */

  if (!noplot) {
    printf("\nMaking plots.\n\n");
    prepfold_plot(&search, &pflags, 0, NULL, ps_only, screening_stats);
  } else {
    printf("\nSkipping plots (--noplot specified). PFD saved.\n");
  }

  /* Free our memory  */

  delete_prepfoldinfo(&search);

  free(candnm);
  free(file_name);
  free(stats_filename);
  free(rawdata_filename);
  free(subint_times_filename);
  free(telescope_name);
  free(outfilenm);
  free(plotfilenm);
  vect_free(parttimes);
  vect_free(obsf);
  printf("Done.\n\n");
  return (0);
}
