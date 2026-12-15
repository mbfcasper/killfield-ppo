/* Gemini, pass two. One decision owns one seat's tables and memory.
 * CUDA plans in binary32 and host C in binary64 for either input storage dtype.
 * Geometry and tactical maps in the tables survive until the next round. */
#ifndef KILLFIELD_KHEUR_GEMINI_H
#define KILLFIELD_KHEUR_GEMINI_H
#ifdef __CUDACC__
#ifndef KF_REAL
#define KF_REAL float
#endif
#define GM_MATH(fn) fn##f
#define GM_FN static __device__ inline
#define GM_TABLE static __device__ const
#else
#ifndef KF_REAL
#define KF_REAL double
#endif
#define GM_MATH(fn) fn
#define GM_FN static inline
#define GM_TABLE static const
#endif
#include "kphys.h"
#ifdef __CUDACC__
typedef char gm_device_float32[sizeof(kf_real)==4 ? 1 : -1];
#else
typedef char gm_host_float64[sizeof(kf_real)==8 ? 1 : -1];
#endif
#define GM_R(value) ((kf_real)(value))

enum { MAX_TOTAL_BULLETS=10, H_BULLET=78, H_BULLET_COMBAT=52, H_OPP=32, N_OPP_RESP=7,
       H_SHOT=52, H_SWEEP=34, MAX_PHANTOM=4, H_PHANTOM=22, MAX_CELLS=120,
       AIM_BINS=18, MAX_BULLETS=5, TANK_TURN_SPEED=10, TANK_MOVE_STEPS=5 };
#define INF GM_R(1e9)
#define DEG GM_R(0.017453292519943295)
#define RAD2DEG GM_R(57.29577951308232)
#define TWO_PI GM_R(6.283185307179586)
#define SHAPE_BW2 GM_R(30.5)
#define SHAPE_BH2 GM_R(40.5)
#define SHAPE_BARREL_HW GM_R(8.5)
#define SHAPE_BARREL_TIP_Y (-GM_R(55.0))
#define SLIDE_MIN GM_R(0.70)
#define SLIDE_MAX GM_R(0.96)
#define SLIDE_DRAG GM_R(0.30)
#define WALL_ALIGN_SPEED GM_R(2.0)

/* Integer frame/turn discounts in the JS scoring formulas. */
GM_TABLE kf_real gm_flight_decay[52]={
    1, 0.9394130628134758, 0.8824969025845955, 0.8290291181804004,
    0.7788007830714049, 0.7316156289466418, 0.6872892787909722, 0.645648526427892,
    0.6065306597126334, 0.569782824730923, 0.5352614285189903, 0.5028315779709409,
    0.4723665527410147, 0.44374731008107987, 0.4168620196785084, 0.391605626676799,
    0.36787944117144233, 0.3455907525769745, 0.32465246735834974, 0.3049827687110593,
    0.2865047968601901, 0.26914634872918386, 0.25283959580474646, 0.23752081909545814,
    0.22313016014842982, 0.2096113871510978, 0.19691167520419406, 0.18498139990730428,
    0.17377394345044514, 0.1632455124539584, 0.15335496684492847, 0.14406365910145327,
    0.1353352832366127, 0.1271357329320356, 0.11943296826671962, 0.11219689052034373,
    0.10539922456186433, 0.0990134083638263, 0.09301448921066349, 0.08737902619542039,
    0.0820849986238988, 0.07711171996831671, 0.07243975703425146, 0.0680508540250102,
    0.06392786120670757, 0.060054667895307945, 0.05641613950377735, 0.0529980584033558,
    0.049787068367863944, 0.04677062238395898, 0.04393693362340742, 0.04127492938579755
};
GM_TABLE kf_real gm_ray_decay[35]={
    1, 0.9555630362682842, 0.9131007162822623, 0.8725252928694238,
    0.8337529180751806, 0.7967034698934616, 0.7613003866968737, 0.7274705090242836,
    0.6951439283988787, 0.6642538428642953, 0.6347364189402819, 0.6065306597126334,
    0.5795782787848095, 0.5538235798307587, 0.5292133415000503, 0.5056967074374725,
    0.48322508118982543, 0.4617520257827378, 0.44123316775998395, 0.4216261054870035,
    0.402890321529133, 0.3849870989234836, 0.36787944117144233, 0.3515319957864631,
    0.3359109812391624, 0.32098411714875263, 0.30672055757655675, 0.2930908272837557,
    0.2800667608216489, 0.26762144432855817, 0.25572915991310063, 0.24436533250890002,
    0.23350647909091338, 0.22313016014842982, 0.21321493331446215
};
GM_TABLE kf_real gm_phantom_decay[22]={
    1, 0.9048374180359595, 0.8187307530779818, 0.7408182206817179,
    0.6703200460356393, 0.6065306597126334, 0.5488116360940264, 0.4965853037914095,
    0.44932896411722156, 0.4065696597405991, 0.36787944117144233, 0.33287108369807955,
    0.30119421191220214, 0.2725317930340126, 0.2465969639416065, 0.22313016014842982,
    0.20189651799465538, 0.18268352405273466, 0.16529888822158653, 0.14956861922263506,
    0.1353352832366127, 0.1224564282529819
};
GM_TABLE kf_real gm_muzzle_decay[12]={
    1, 0.8668778997501816, 0.751477293075286, 0.6514390575310556,
    0.5647181220077593, 0.4895416595569531, 0.42437284567695, 0.36787944117144233,
    0.31890655732397044, 0.2764530466295643, 0.2396510364417758, 0.20774818714360085
};
GM_TABLE kf_real gm_turn_decay[19]={
    1, 0.8958341352965282, 0.8025187979624785, 0.7189237334319262,
    0.6440364210831414, 0.5769498103804866, 0.5168513344916992, 0.46301306831122807,
    0.4147829116815814, 0.3715766910220457, 0.33287108369807955, 0.2981972794298874,
    0.26713530196585034, 0.23930892224375455, 0.21438110142697794, 0.19204990862075413,
    0.17204486382305054, 0.1541236618151314, 0.13806923731089282
};
GM_TABLE int MOVE_REVERSE_MAP[9] = {6,7,8,3,4,5,0,1,2};
GM_TABLE int MOVES_ALL[9] = {0,1,2,3,4,5,6,7,8};
GM_TABLE int MOVES_DRIVE[7] = {0,1,2,4,6,7,8};
GM_TABLE int MOVES_LATE[6] = {0,2,4,6,7,8};
GM_TABLE int STAGE_LENS[5] = {1,1,3,6,10}, STAGE_BEAMS[5] = {9,10,9,9,9};
GM_TABLE int EMERG_LENS[6] = {1,2,3,5,7,10}, EMERG_BEAMS[6] = {9,12,10,10,9,9};
GM_TABLE int POST_EPOCHS[8] = {1,3,5,8,11,15,18,17};
/* Binary64 JS launch vectors and 20-degree bins for the four possible
 * reflection signs. Some rays lie exactly on bin edges; atan2 implementations
 * can round them to opposite sides. Scale classes index identical bin rows. */
GM_TABLE kf_real gm_ray_dir[72][2]={
  {0.9983081582712682, 0.05814482891047583},
  {0.984807753012208, 0.17364817766693033},
  {0.9579895123154889, 0.2868032327110902},
  {0.918216106880274, 0.3960797660391568},
  {0.8660254037844387, 0.49999999999999994},
  {0.8021231927550438, 0.5971585917027862},
  {0.7273736415730486, 0.6862416378687336},
  {0.6427876096865395, 0.7660444431189779},
  {0.549508978070806, 0.8354878114129364},
  {0.4487991802004623, 0.8936326403234122},
  {0.3420201433256686, 0.9396926207859084},
  {0.23061587074244025, 0.9730448705798238},
  {0.1160929141252303, 0.993238357741943},
  {6.123233995736766e-17, 1},
  {-0.11609291412523018, 0.993238357741943},
  {-0.23061587074244014, 0.9730448705798238},
  {-0.3420201433256687, 0.9396926207859084},
  {-0.44879918020046217, 0.8936326403234123},
  {-0.549508978070806, 0.8354878114129364},
  {-0.6427876096865394, 0.766044443118978},
  {-0.7273736415730484, 0.6862416378687339},
  {-0.8021231927550438, 0.5971585917027862},
  {-0.8660254037844387, 0.49999999999999994},
  {-0.918216106880274, 0.3960797660391568},
  {-0.9579895123154888, 0.2868032327110906},
  {-0.984807753012208, 0.1736481776669307},
  {-0.9983081582712682, 0.05814482891047573},
  {-0.9983081582712682, -0.05814482891047593},
  {-0.9848077530122081, -0.17364817766693003},
  {-0.957989512315489, -0.28680323271108993},
  {-0.918216106880274, -0.39607976603915696},
  {-0.8660254037844386, -0.5000000000000001},
  {-0.802123192755044, -0.597158591702786},
  {-0.7273736415730488, -0.6862416378687334},
  {-0.6427876096865395, -0.7660444431189779},
  {-0.5495089780708059, -0.8354878114129365},
  {-0.4487991802004624, -0.8936326403234122},
  {-0.3420201433256694, -0.9396926207859082},
  {-0.2306158707424404, -0.9730448705798238},
  {-0.11609291412522998, -0.993238357741943},
  {-1.8369701987210297e-16, -1},
  {0.1160929141252305, -0.9932383577419429},
  {0.23061587074244003, -0.9730448705798239},
  {0.34202014332566816, -0.9396926207859085},
  {0.44879918020046206, -0.8936326403234123},
  {0.5495089780708056, -0.8354878114129367},
  {0.6427876096865386, -0.7660444431189787},
  {0.727373641573049, -0.6862416378687334},
  {0.8021231927550437, -0.5971585917027863},
  {0.8660254037844388, -0.49999999999999967},
  {0.918216106880274, -0.3960797660391569},
  {0.9579895123154887, -0.2868032327110907},
  {0.984807753012208, -0.1736481776669304},
  {0.9983081582712682, -0.0581448289104763},
  {0.984807753012208, 0.17364817766693033},
  {0.8660254037844387, 0.49999999999999994},
  {0.6427876096865394, 0.766044443118978},
  {0.3420201433256688, 0.9396926207859083},
  {6.123233995736766e-17, 1},
  {-0.3420201433256685, 0.9396926207859084},
  {-0.6427876096865394, 0.766044443118978},
  {-0.8660254037844385, 0.5000000000000003},
  {-0.984807753012208, 0.17364817766693028},
  {-0.9848077530122081, -0.17364817766693003},
  {-0.8660254037844386, -0.5000000000000001},
  {-0.6427876096865395, -0.7660444431189779},
  {-0.34202014332566855, -0.9396926207859084},
  {-1.8369701987210297e-16, -1},
  {0.342020143325669, -0.9396926207859083},
  {0.6427876096865393, -0.7660444431189781},
  {0.8660254037844388, -0.49999999999999967},
  {0.984807753012208, -0.1736481776669304}
};
GM_TABLE unsigned char gm_scale_class[12][10]={
  {0,1,2,3,0,4,4,4,4,2},
  {0,1,2,3,0,4,4,4,4,2},
  {4,1,2,3,0,4,4,4,4,2},
  {0,0,2,3,0,4,4,4,4,2},
  {0,0,2,3,0,4,4,4,4,2},
  {0,0,0,3,0,4,4,4,4,2},
  {3,3,3,3,0,4,4,4,4,2},
  {0,0,0,0,0,4,4,4,4,2},
  {0,0,0,0,0,4,4,4,4,2},
  {2,2,2,2,2,4,4,4,4,2},
  {0,0,0,0,0,0,4,4,4,2},
  {4,4,4,4,4,4,4,4,4,2}
};
GM_TABLE unsigned char gm_ray_bin[5][72][4]={
{
{13,4,13,4}, {14,4,13,5}, {14,3,12,5}, {14,3,12,5}, {15,3,12,6}, {15,2,11,6}, {15,2,11,6}, {16,2,11,7}, {16,1,10,7}, {16,1,10,7}, {17,0,10,8}, {17,0,9,8}, {17,0,9,8}, {17,0,9,9}, {0,17,8,9}, {0,17,8,9}, {0,17,8,10}, {1,16,7,10}, {1,16,7,10}, {2,16,7,11}, {2,15,6,11}, {2,15,6,11}, {3,15,6,12}, {3,14,5,12}, {3,14,5,12}, {3,14,5,13}, {4,13,4,13}, {4,13,4,13}, {4,13,4,14}, {5,12,3,14}, {5,12,3,14}, {6,12,2,15}, {6,11,2,15}, {6,11,2,15}, {7,11,2,16}, {7,10,1,16}, {7,10,1,16}, {7,10,1,16}, {8,9,0,17}, {8,9,0,17}, {9,9,0,17}, {9,8,17,0}, {9,8,17,0}, {9,8,17,0}, {10,7,16,1}, {10,7,16,1}, {10,7,16,1}, {11,6,15,2}, {11,6,15,2}, {12,5,15,3}, {12,5,14,3}, {12,5,14,3}, {13,5,14,4}, {13,4,13,4}, {14,4,13,5}, {15,3,12,6}, {16,2,11,7}, {17,1,10,8}, {17,0,9,9}, {0,17,8,10}, {2,16,7,11}, {2,15,6,12}, {4,14,5,13}, {4,13,4,14}, {6,12,2,15}, {7,11,2,16}, {8,10,0,17}, {9,9,0,17}, {10,8,17,1}, {11,7,16,1}, {12,5,15,3}, {13,5,14,4}
},
{
{13,4,13,4}, {14,4,13,5}, {14,3,12,5}, {14,3,12,5}, {15,3,12,6}, {15,2,11,6}, {15,2,11,6}, {16,2,11,7}, {16,1,10,7}, {16,1,10,7}, {17,0,10,8}, {17,0,9,8}, {17,0,9,8}, {17,0,9,9}, {0,17,8,9}, {0,17,8,9}, {1,17,8,10}, {1,16,7,10}, {1,16,7,10}, {2,16,7,11}, {2,15,6,11}, {2,15,6,11}, {3,15,6,12}, {3,14,5,12}, {3,14,5,12}, {3,14,5,13}, {4,13,4,13}, {4,13,4,13}, {4,13,4,14}, {5,12,3,14}, {5,12,3,14}, {6,12,3,15}, {6,11,2,15}, {6,11,2,15}, {7,11,2,16}, {7,10,1,16}, {7,10,1,16}, {7,10,1,16}, {8,9,0,17}, {8,9,0,17}, {9,9,0,17}, {9,8,17,0}, {9,8,17,0}, {9,8,17,0}, {10,7,16,1}, {10,7,16,1}, {10,7,16,1}, {11,6,15,2}, {11,6,15,2}, {12,5,15,3}, {12,5,14,3}, {12,5,14,3}, {13,5,14,4}, {13,4,13,4}, {14,4,13,5}, {15,3,12,6}, {16,2,11,7}, {17,1,10,8}, {17,0,9,9}, {0,17,8,10}, {2,16,7,11}, {2,15,6,12}, {4,14,5,13}, {4,13,4,14}, {6,12,3,15}, {7,11,2,16}, {8,10,0,17}, {9,9,0,17}, {10,8,17,1}, {11,7,16,1}, {12,5,15,3}, {13,5,14,4}
},
{
{13,4,13,4}, {14,4,13,5}, {14,3,12,5}, {14,3,12,5}, {15,3,12,6}, {15,2,11,6}, {15,2,11,6}, {16,2,11,7}, {16,1,10,7}, {16,1,10,7}, {17,0,10,8}, {17,0,9,8}, {17,0,9,8}, {17,0,9,9}, {0,17,8,9}, {0,17,8,9}, {1,17,8,10}, {1,16,7,10}, {1,16,7,10}, {2,16,7,11}, {2,15,6,11}, {2,15,6,11}, {3,15,6,12}, {3,14,5,12}, {3,14,5,12}, {3,14,5,13}, {4,13,4,13}, {4,13,4,13}, {4,13,4,14}, {5,12,3,14}, {5,12,3,14}, {6,12,2,15}, {6,11,2,15}, {6,11,2,15}, {7,11,2,16}, {7,10,1,16}, {7,10,1,16}, {7,10,1,16}, {8,9,0,17}, {8,9,0,17}, {9,9,0,17}, {9,8,17,0}, {9,8,17,0}, {9,8,17,0}, {10,7,16,1}, {10,7,16,1}, {10,7,16,1}, {11,6,15,2}, {11,6,15,2}, {12,5,15,3}, {12,5,14,3}, {12,5,14,3}, {13,5,14,4}, {13,4,13,4}, {14,4,13,5}, {15,3,12,6}, {16,2,11,7}, {17,1,10,8}, {17,0,9,9}, {0,17,8,10}, {2,16,7,11}, {2,15,6,12}, {4,14,5,13}, {4,13,4,14}, {6,12,2,15}, {7,11,2,16}, {8,10,0,17}, {9,9,0,17}, {10,8,17,1}, {11,7,16,1}, {12,5,15,3}, {13,5,14,4}
},
{
{13,4,13,4}, {14,4,13,5}, {14,3,12,5}, {14,3,12,5}, {15,3,12,6}, {15,2,11,6}, {15,2,11,6}, {16,2,11,7}, {16,1,10,7}, {16,1,10,7}, {17,0,10,8}, {17,0,9,8}, {17,0,9,8}, {17,0,9,9}, {0,17,8,9}, {0,17,8,9}, {1,17,8,10}, {1,16,7,10}, {1,16,7,10}, {2,16,7,11}, {2,15,6,11}, {2,15,6,11}, {3,15,6,12}, {3,14,5,12}, {3,14,5,12}, {3,14,5,13}, {4,13,4,13}, {4,13,4,13}, {4,13,4,14}, {5,12,3,14}, {5,12,3,14}, {6,12,2,15}, {6,11,2,15}, {6,11,2,15}, {7,11,2,16}, {7,10,1,16}, {7,10,1,16}, {7,10,1,16}, {8,9,0,17}, {8,9,0,17}, {9,9,0,17}, {9,8,17,0}, {9,8,17,0}, {9,8,17,0}, {10,7,16,1}, {10,7,16,1}, {10,7,16,1}, {11,6,15,2}, {11,6,15,2}, {12,6,15,3}, {12,5,14,3}, {12,5,14,3}, {13,5,14,4}, {13,4,13,4}, {14,4,13,5}, {15,3,12,6}, {16,2,11,7}, {17,1,10,8}, {17,0,9,9}, {0,17,8,10}, {2,16,7,11}, {2,15,6,12}, {4,14,5,13}, {4,13,4,14}, {6,12,2,15}, {7,11,2,16}, {8,10,0,17}, {9,9,0,17}, {10,8,17,1}, {11,7,16,1}, {12,6,15,3}, {13,5,14,4}
},
{
{13,4,13,4}, {14,4,13,5}, {14,3,12,5}, {14,3,12,5}, {15,3,12,6}, {15,2,11,6}, {15,2,11,6}, {16,2,11,7}, {16,1,10,7}, {16,1,10,7}, {17,0,10,8}, {17,0,9,8}, {17,0,9,8}, {17,0,9,9}, {0,17,8,9}, {0,17,8,9}, {0,17,8,10}, {1,16,7,10}, {1,16,7,10}, {2,16,7,11}, {2,15,6,11}, {2,15,6,11}, {3,15,6,12}, {3,14,5,12}, {3,14,5,12}, {3,14,5,13}, {4,13,4,13}, {4,13,4,13}, {4,13,4,14}, {5,12,3,14}, {5,12,3,14}, {6,12,3,15}, {6,11,2,15}, {6,11,2,15}, {7,11,2,16}, {7,10,1,16}, {7,10,1,16}, {7,10,1,16}, {8,9,0,17}, {8,9,0,17}, {9,9,0,17}, {9,8,17,0}, {9,8,17,0}, {9,8,17,0}, {10,7,16,1}, {10,7,16,1}, {10,7,16,1}, {11,6,15,2}, {11,6,15,2}, {12,5,15,3}, {12,5,14,3}, {12,5,14,3}, {13,5,14,4}, {13,4,13,4}, {14,4,13,5}, {15,3,12,6}, {16,2,11,7}, {17,1,10,8}, {17,0,9,9}, {0,17,8,10}, {2,16,7,11}, {2,15,6,12}, {4,14,5,13}, {4,13,4,14}, {6,12,3,15}, {7,11,2,16}, {8,10,0,17}, {9,9,0,17}, {10,8,17,1}, {11,7,16,1}, {12,5,15,3}, {13,5,14,4}
}
};

typedef struct { kf_real x,y,rotation; int alive; } gm_tank;
typedef struct { kf_real x,y,vx,vy; int owner,hasBounced,life; long long id; } gm_bullet;
typedef struct {
    unsigned char pending, initialized;
    int roundFrame, oppDeadFrame, stallTimer, framesSinceMyFire, oppLastMove, oppMoveStreak;
    int oppFiredLastFrame, lastMove, myTriggerReleased, posHistCount, prevOppAlive;
    kf_real posHistX[12],posHistY[12],visitHeat[MAX_CELLS];
} gm_memory;
typedef struct {
    int W,H,N;
    kf_real scale,invScale,halfT,invDispScale,maxTankRSq,muzzleOffset,bulletSubSpeed,bulletFrameSpeed;
    kf_real fwdStep,revStep,eps;
    kf_real pX[21],pY[21],sepOffX[40],sepOffY[40];
    kf_real latCos[36],latSin[36],optDx[324],optDy[324],optRot[324];
    kf_real cellCx[MAX_CELLS],cellCy[MAX_CELLS];
    int adjOff[MAX_CELLS+1], adjTo[MAX_CELLS*8],deadEndDepth[MAX_CELLS];
    unsigned char reachable[MAX_CELLS];
    kf_real adjCost[MAX_CELLS*8];
    /* 416 undirected grid edges and at most four Dijkstra seeds. */
    int heapNode[420];
    kf_real heapVal[420];
} gm_env;
typedef struct {
    kf_real cov,weightedScore;
    int isCheckmate,isPointBlank,isFastDirect,isFastBank,minHitT,maxNewDeathT,hitBounces;
    int hitCont,hitHunter,hitStay,selfBounceEarly,selfReboundClose;
} gm_shot_eval;
typedef struct { kf_real bestAngle,bestQuality; int bestTurnFrames; } gm_sweep;
typedef struct { int safeCount; kf_real bestOwnClear; } gm_safety;
typedef struct {
#ifdef GM_COUNT_WORK
    int tankSteps, bulletSteps;
#endif
    gm_sweep sweepOut;
    int nLiveBullets,liveBulletHoriz,nPhantom,cachedOppCell,cachedRayFrame,cachedStallMode;
    kf_real totalOppWeight,aliveOppWeight,maxShotScore,cachedRayOppX,cachedRayOppY;
} gm_policy;

#ifndef GM_LANES
#define GM_LANES 1
#endif
typedef struct {
    kf_real pX[(12) * GM_LANES];
    kf_real pY[(12) * GM_LANES];
    kf_real pRot[(12) * GM_LANES];
    signed char pM0[(12) * GM_LANES];
    signed char pPrevM[(12) * GM_LANES];
    unsigned char pAlive[(12) * GM_LANES];
    short pDeathT[(12) * GM_LANES];
    kf_real pWallPen[(12) * GM_LANES];
    kf_real pRiskPen[(12) * GM_LANES];
    kf_real pShotBonus[(12) * GM_LANES];
    kf_real pSt1Bonus[(12) * GM_LANES];
    kf_real pSt2Bonus[(12) * GM_LANES];
    unsigned char pPhMask[(12) * GM_LANES];
    kf_real pMinClear[(12) * GM_LANES];
    kf_real pScore[(12) * GM_LANES];
    kf_real cX[(90) * GM_LANES];
    kf_real cY[(90) * GM_LANES];
    kf_real cRot[(90) * GM_LANES];
    signed char cM0[(90) * GM_LANES];
    signed char cPrevM[(90) * GM_LANES];
    unsigned char cAlive[(90) * GM_LANES];
    short cDeathT[(90) * GM_LANES];
    kf_real cWallPen[(90) * GM_LANES];
    kf_real cRiskPen[(90) * GM_LANES];
    kf_real cShotBonus[(90) * GM_LANES];
    kf_real cSt1Bonus[(90) * GM_LANES];
    kf_real cSt2Bonus[(90) * GM_LANES];
    unsigned char cPhMask[(90) * GM_LANES];
    kf_real cMinClear[(90) * GM_LANES];
    kf_real cScore[(90) * GM_LANES];
    unsigned char selectedChild[12 * GM_LANES];
    int sortOrder[(90) * GM_LANES];
    unsigned char selectedFlag[(90) * GM_LANES];
    int bestPerM0[(9) * GM_LANES];
    kf_real bestM0Score[(9) * GM_LANES];
    unsigned char bestM0Alive[(9) * GM_LANES];
    short bestM0DeathT[(9) * GM_LANES];
    kf_real bestM0St1Forfeit[(9) * GM_LANES];
    kf_real emergScore[(9) * GM_LANES];
    unsigned char emergAlive[(9) * GM_LANES];
    short emergDeathT[(9) * GM_LANES];
    kf_real shotOffense[(9) * GM_LANES];
    unsigned char shotHighVal[(9) * GM_LANES];
    kf_real shotCovArr[(9) * GM_LANES];
    signed char fireOrder[(9) * GM_LANES];
    unsigned char sweepTested[(36) * GM_LANES];
} gm_beam_tables;
typedef struct {
    gm_env env[GM_LANES];
    gm_policy policy[GM_LANES];
    kf_real bX[(MAX_TOTAL_BULLETS * H_BULLET) * GM_LANES];
    kf_real bY[(MAX_TOTAL_BULLETS * H_BULLET) * GM_LANES];
    unsigned char bBounced[(MAX_TOTAL_BULLETS * H_BULLET) * GM_LANES];
    unsigned char bAlive[(MAX_TOTAL_BULLETS * H_BULLET) * GM_LANES];
    signed char bOwner[(MAX_TOTAL_BULLETS) * GM_LANES];
#ifndef GM_WARP
    kf_real oppX[(N_OPP_RESP * H_OPP) * GM_LANES];
    kf_real oppY[(N_OPP_RESP * H_OPP) * GM_LANES];
    kf_real oppRot[(N_OPP_RESP * H_OPP) * GM_LANES];
#endif
    short oppOldDeathT[(N_OPP_RESP) * GM_LANES];
    kf_real oppWeight[(N_OPP_RESP) * GM_LANES];
    kf_real oppHunterMuzX[(H_OPP) * GM_LANES];
    kf_real oppHunterMuzY[(H_OPP) * GM_LANES];
    signed char oppRespMoves[(N_OPP_RESP) * GM_LANES];
    kf_real phX[(MAX_PHANTOM * H_PHANTOM) * GM_LANES];
    kf_real phY[(MAX_PHANTOM * H_PHANTOM) * GM_LANES];
    unsigned char phActive[(MAX_PHANTOM * H_PHANTOM) * GM_LANES];
    kf_real phWeight[(MAX_PHANTOM) * GM_LANES];
    kf_real phUsedRot[(MAX_PHANTOM) * GM_LANES];
    signed char phUsedT[(MAX_PHANTOM) * GM_LANES];
    kf_real candShotX[(9 * H_SHOT) * GM_LANES];
    kf_real candShotY[(9 * H_SHOT) * GM_LANES];
    unsigned char candShotBounces[(9 * H_SHOT) * GM_LANES];
    kf_real candPostX[(9) * GM_LANES];
    kf_real candPostY[(9) * GM_LANES];
    kf_real candPostRot[(9) * GM_LANES];
#ifndef GM_WARP
    kf_real tmpShotX[(H_SHOT) * GM_LANES];
    kf_real tmpShotY[(H_SHOT) * GM_LANES];
    unsigned char tmpShotBounces[(H_SHOT) * GM_LANES];
#endif
    kf_real shotScore[(MAX_CELLS) * GM_LANES];
    kf_real bankScore[(MAX_CELLS) * GM_LANES];
    unsigned char losCell[(MAX_CELLS) * GM_LANES];
    float cellAimHist[(MAX_CELLS * AIM_BINS) * GM_LANES];
    kf_real cellBestAimDeg[(MAX_CELLS) * GM_LANES];
    unsigned char cellHasAim[(MAX_CELLS) * GM_LANES];
    int rayStamp[(MAX_CELLS) * GM_LANES];
    kf_real oppDist[(MAX_CELLS) * GM_LANES];
    int oppNext[(MAX_CELLS) * GM_LANES];
    kf_real navDist[(MAX_CELLS) * GM_LANES];
    int navNext[(MAX_CELLS) * GM_LANES];
    int dijkSeeds[(MAX_CELLS) * GM_LANES];
    kf_real dijkVals[(MAX_CELLS) * GM_LANES];
#ifndef GM_WARP
    gm_beam_tables beam;
#endif
} gm_tables;
#define GM_AT(g, field, index) ((g)->work->field[(index)*GM_LANES+(g)->lane])
#define GM_COLUMN(g, field) (&(g)->work->field[(g)->lane])
/* GM_GROUP is one for the reference paths. In the cooperative kernel GM_LANES
 * (the global table stride) is one and a full warp owns this workspace. */
#ifdef GM_WARP
#define GM_WORKER (int)(threadIdx.x & 31)
#define GM_RESPONSE(g,field,i) ((g)->shared->field[((i)%H_OPP)*N_OPP_RESP+(i)/H_OPP])
#define GM_PHASE static __device__ __noinline__
#define GM_GROUP 32
#define GM_PATH(path,t,horizon,count) ((t)*(count)+(path))
#define GM_SHOT_OFFSET(m) (m)
#define GM_CAND_STRIDE 9
#define GM_SYNC() __syncwarp(0xffffffffu)
#define GM_FROM0(v) __shfl_sync(0xffffffffu, (v), 0)
typedef struct {
    kf_real oppX[N_OPP_RESP*H_OPP],oppY[N_OPP_RESP*H_OPP],oppRot[N_OPP_RESP*H_OPP];
    unsigned char bands[27*23];
    kf_real gx[13], gy[11];
    gm_bullet bullets[MAX_TOTAL_BULLETS];
    union {
        unsigned short rayEvent[MAX_CELLS][33];
        struct {
            unsigned char queue[MAX_CELLS], peeled[MAX_CELLS], order[MAX_CELLS];
            signed char degree[MAX_CELLS], parent[MAX_CELLS];
        } peel;
        struct {
            gm_beam_tables beam;
            kf_real x[H_SWEEP*18], y[H_SWEEP*18];
            unsigned char bounces[H_SWEEP*18];
        } flight;
    } scratch;
} gm_shared;
#define GM_BEAM(g,field,index) ((g)->shared->scratch.flight.beam.field[index])
#define GM_TMP(g,field) (&(g)->shared->scratch.flight.field[GM_WORKER])
#define GM_TMP_X(g) GM_TMP(g,x)
#define GM_TMP_Y(g) GM_TMP(g,y)
#define GM_TMP_B(g) GM_TMP(g,bounces)
#define GM_TMP_STRIDE 18
#else
#define GM_RESPONSE(g,field,i) GM_AT(g,field,i)
#define GM_WORKER 0
#define GM_PHASE GM_FN
#define GM_GROUP 1
#define GM_PATH(path,t,horizon,count) ((path)*(horizon)+(t))
#define GM_SHOT_OFFSET(m) ((m)*H_SHOT*GM_LANES)
#define GM_CAND_STRIDE GM_LANES
#define GM_SYNC() ((void)0)
#define GM_FROM0(v) (v)
#define GM_BEAM(g,field,index) ((g)->work->beam.field[(index)*GM_LANES+(g)->lane])
#define GM_TMP_X(g) GM_COLUMN(g,tmpShotX)
#define GM_TMP_Y(g) GM_COLUMN(g,tmpShotY)
#define GM_TMP_B(g) GM_COLUMN(g,tmpShotBounces)
#define GM_TMP_STRIDE GM_LANES
#endif
typedef struct {
#ifdef GM_WARP
    gm_shared *shared;
#endif
    kf_maze maze;
    gm_tables *work;
    gm_env *env;
    gm_policy *policy;
    int lane;
    gm_memory *memory;
    /* Frame-local rollout outputs stay with the decision thread. */
    kf_real outX,outY,outRot,bOutX,bOutY,bOutVx,bOutVy;
    int outHit,outSlide,bOutBounces;
    gm_tank me,opp;
    int count,mySeat,oppSeat,previousOppMove,triggerReleased;
    unsigned int rng;
#ifdef GM_WARP
    gm_bullet *bullets;
#else
    gm_bullet bullets[MAX_TOTAL_BULLETS];
#endif
} gm_state;

GM_FN kf_real gm_min(kf_real a,kf_real b) { return a<b ? a : b; }
GM_FN kf_real gm_max(kf_real a,kf_real b) { return a>b ? a : b; }
/* The JS tie noise can be smaller than one float ULP at combat scores. */
GM_FN int gm_beats(kf_real score,kf_real jitter,kf_real best,kf_real bestJitter) {
#ifdef __CUDACC__
    return score-best > bestJitter-jitter;
#else
    return score+jitter > best+bestJitter;
#endif
}
GM_FN kf_real gm_rng(gm_state *g) {
    unsigned int s=g->rng;
    s^=s<<13; s^=s>>17; s^=s<<5;
    g->rng=s;
    return s / GM_R(4294967296.0);
}
GM_FN kf_real gm_round(kf_real x) { return GM_MATH(floor)(x+GM_R(0.5)); }
GM_FN kf_real gm_hypot(kf_real x,kf_real y) {
    kf_real m=gm_max(kf_abs(x),kf_abs(y));
    if(m==0) return 0;
    x/=m; y/=m;
    return m*GM_MATH(sqrt)(x*x+y*y);
}
GM_FN int gm_cellOf(gm_state *g,kf_real x,kf_real y) {
    gm_env *env=g->env;
    int cx=(int)kf_clamp(GM_MATH(floor)(x*env->invScale),0,env->W-1);
    int cy=(int)kf_clamp(GM_MATH(floor)(y*env->invScale),0,env->H-1);
    return cx*env->H+cy;
}
GM_FN int gm_latticeIdx(kf_real rot) {
    int q=(int)gm_round(rot*GM_R(0.1));
    return kf_abs(rot-q*GM_R(10.0))<GM_R(1e-7) ? (q%36+36)%36 : -1;
}
GM_FN int gm_wallHit(gm_state *g,kf_real x,kf_real y) {
    const kf_maze *m=&g->maze;
    int nx=(int)kf_clamp(gm_round(x*g->env->invScale),0,m->max_x);
    int ny=(int)kf_clamp(gm_round(y*g->env->invScale),0,m->max_y);
    int ix=2*nx+1+kf_side(x-m->gx[nx],m->half);
    int iy=2*ny+1+kf_side(y-m->gy[ny],m->half);
    return m->bands[ix*m->stride+iy]!=0;
}
/* The even-degree headings cover all five substeps of a lattice turn.
 * Values use the reference JS arithmetic at the indicated signed angle. */
GM_TABLE kf_real gm_heading[][2]={
    {-1.8369701987210297e-16, 1},
    {-0.03489949670250076, 0.9993908270190958},
    {-0.06975647374412558, 0.9975640502598242},
    {-0.10452846326765336, 0.9945218953682734},
    {-0.13917310096006583, 0.9902680687415703},
    {-0.17364817766693033, 0.984807753012208},
    {-0.2079116908177598, 0.9781476007338056},
    {-0.24192189559966779, 0.9702957262759965},
    {-0.2756373558169989, 0.961261695938319},
    {-0.30901699437494756, 0.9510565162951535},
    {-0.34202014332566855, 0.9396926207859084},
    {-0.3746065934159123, 0.9271838545667873},
    {-0.4067366430758001, 0.913545457642601},
    {-0.43837114678907774, 0.8987940462991668},
    {-0.46947156278589075, 0.882947592858927},
    {-0.5000000000000004, 0.8660254037844384},
    {-0.529919264233205, 0.848048096156426},
    {-0.5591929034707466, 0.8290375725550418},
    {-0.5877852522924732, 0.8090169943749473},
    {-0.6156614753256581, 0.7880107536067221},
    {-0.6427876096865395, 0.7660444431189779},
    {-0.6691306063588581, 0.7431448254773944},
    {-0.6946583704589973, 0.7193398003386512},
    {-0.7193398003386511, 0.6946583704589974},
    {-0.7431448254773942, 0.6691306063588582},
    {-0.766044443118978, 0.6427876096865393},
    {-0.788010753606722, 0.6156614753256582},
    {-0.8090169943749476, 0.587785252292473},
    {-0.8290375725550418, 0.5591929034707467},
    {-0.8480480961564261, 0.5299192642332048},
    {-0.8660254037844386, 0.5000000000000001},
    {-0.8829475928589269, 0.46947156278589086},
    {-0.8987940462991669, 0.43837114678907746},
    {-0.9135454576426009, 0.4067366430758002},
    {-0.9271838545667874, 0.374606593415912},
    {-0.9396926207859084, 0.34202014332566866},
    {-0.9510565162951536, 0.3090169943749473},
    {-0.9612616959383189, 0.275637355816999},
    {-0.9702957262759965, 0.2419218955996675},
    {-0.9781476007338056, 0.2079116908177595},
    {-0.984807753012208, 0.17364817766693047},
    {-0.9902680687415703, 0.13917310096006552},
    {-0.9945218953682733, 0.1045284632676535},
    {-0.9975640502598242, 0.06975647374412527},
    {-0.9993908270190958, 0.0348994967025009},
    {-1, -1.2246467991473532e-16},
    {-0.9993908270190958, -0.03489949670250114},
    {-0.9975640502598242, -0.06975647374412552},
    {-0.9945218953682733, -0.10452846326765373},
    {-0.9902680687415704, -0.13917310096006533},
    {-0.984807753012208, -0.17364817766693028},
    {-0.9781476007338057, -0.20791169081775931},
    {-0.9702957262759965, -0.24192189559966773},
    {-0.9612616959383189, -0.2756373558169992},
    {-0.9510565162951535, -0.3090169943749475},
    {-0.9396926207859083, -0.3420201433256689},
    {-0.9271838545667873, -0.37460659341591224},
    {-0.9135454576426008, -0.40673664307580043},
    {-0.898794046299167, -0.4383711467890773},
    {-0.882947592858927, -0.4694715627858907},
    {-0.8660254037844387, -0.49999999999999994},
    {-0.848048096156426, -0.5299192642332049},
    {-0.8290375725550416, -0.5591929034707469},
    {-0.8090169943749473, -0.5877852522924732},
    {-0.7880107536067219, -0.6156614753256584},
    {-0.7660444431189779, -0.6427876096865395},
    {-0.743144825477394, -0.6691306063588583},
    {-0.7193398003386512, -0.6946583704589971},
    {-0.6946583704589974, -0.7193398003386511},
    {-0.6691306063588582, -0.7431448254773942},
    {-0.6427876096865394, -0.766044443118978},
    {-0.6156614753256583, -0.788010753606722},
    {-0.587785252292473, -0.8090169943749475},
    {-0.5591929034707467, -0.8290375725550417},
    {-0.5299192642332048, -0.8480480961564261},
    {-0.4999999999999998, -0.8660254037844387},
    {-0.4694715627858909, -0.8829475928589269},
    {-0.4383711467890775, -0.8987940462991669},
    {-0.40673664307580026, -0.9135454576426009},
    {-0.37460659341591207, -0.9271838545667874},
    {-0.3420201433256687, -0.9396926207859084},
    {-0.30901699437494734, -0.9510565162951536},
    {-0.27563735581699905, -0.9612616959383189},
    {-0.24192189559966779, -0.9702957262759965},
    {-0.20791169081775934, -0.9781476007338057},
    {-0.1736481776669303, -0.984807753012208},
    {-0.13917310096006535, -0.9902680687415704},
    {-0.10452846326765355, -0.9945218953682733},
    {-0.06975647374412533, -0.9975640502598242},
    {-0.034899496702500955, -0.9993908270190958},
    {6.123233995736766e-17, -1},
    {0.03489949670250108, -0.9993908270190958},
    {0.06975647374412523, -0.9975640502598242},
    {0.10452846326765346, -0.9945218953682733},
    {0.13917310096006547, -0.9902680687415704},
    {0.17364817766693041, -0.984807753012208},
    {0.20791169081775945, -0.9781476007338056},
    {0.24192189559966767, -0.9702957262759965},
    {0.27563735581699916, -0.9612616959383189},
    {0.30901699437494745, -0.9510565162951535},
    {0.3420201433256688, -0.9396926207859083},
    {0.37460659341591196, -0.9271838545667874},
    {0.4067366430758002, -0.9135454576426009},
    {0.43837114678907746, -0.898794046299167},
    {0.46947156278589086, -0.8829475928589269},
    {0.5000000000000001, -0.8660254037844386},
    {0.5299192642332049, -0.848048096156426},
    {0.5591929034707468, -0.8290375725550417},
    {0.5877852522924731, -0.8090169943749475},
    {0.6156614753256583, -0.788010753606722},
    {0.6427876096865394, -0.766044443118978},
    {0.6691306063588582, -0.7431448254773942},
    {0.6946583704589973, -0.7193398003386511},
    {0.7193398003386512, -0.6946583704589973},
    {0.7431448254773942, -0.6691306063588582},
    {0.766044443118978, -0.6427876096865393},
    {0.7880107536067219, -0.6156614753256583},
    {0.8090169943749475, -0.5877852522924731},
    {0.8290375725550416, -0.5591929034707469},
    {0.848048096156426, -0.5299192642332049},
    {0.8660254037844387, -0.49999999999999994},
    {0.882947592858927, -0.4694715627858908},
    {0.898794046299167, -0.4383711467890774},
    {0.9135454576426009, -0.4067366430758002},
    {0.9271838545667874, -0.374606593415912},
    {0.9396926207859084, -0.3420201433256687},
    {0.9510565162951535, -0.3090169943749474},
    {0.9612616959383189, -0.27563735581699916},
    {0.9702957262759965, -0.24192189559966773},
    {0.9781476007338057, -0.20791169081775934},
    {0.984807753012208, -0.17364817766693033},
    {0.9902680687415704, -0.13917310096006544},
    {0.9945218953682733, -0.10452846326765347},
    {0.9975640502598242, -0.0697564737441253},
    {0.9993908270190958, -0.03489949670250097},
    {1, 0},
    {0.9993908270190958, 0.03489949670250097},
    {0.9975640502598242, 0.0697564737441253},
    {0.9945218953682733, 0.10452846326765347},
    {0.9902680687415704, 0.13917310096006544},
    {0.984807753012208, 0.17364817766693033},
    {0.9781476007338057, 0.20791169081775934},
    {0.9702957262759965, 0.24192189559966773},
    {0.9612616959383189, 0.27563735581699916},
    {0.9510565162951535, 0.3090169943749474},
    {0.9396926207859084, 0.3420201433256687},
    {0.9271838545667874, 0.374606593415912},
    {0.9135454576426009, 0.4067366430758002},
    {0.898794046299167, 0.4383711467890774},
    {0.882947592858927, 0.4694715627858908},
    {0.8660254037844387, 0.49999999999999994},
    {0.848048096156426, 0.5299192642332049},
    {0.8290375725550416, 0.5591929034707469},
    {0.8090169943749475, 0.5877852522924731},
    {0.7880107536067219, 0.6156614753256583},
    {0.766044443118978, 0.6427876096865393},
    {0.7431448254773942, 0.6691306063588582},
    {0.7193398003386512, 0.6946583704589973},
    {0.6946583704589973, 0.7193398003386511},
    {0.6691306063588582, 0.7431448254773942},
    {0.6427876096865394, 0.766044443118978},
    {0.6156614753256583, 0.788010753606722},
    {0.5877852522924731, 0.8090169943749475},
    {0.5591929034707468, 0.8290375725550417},
    {0.5299192642332049, 0.848048096156426},
    {0.5000000000000001, 0.8660254037844386},
    {0.46947156278589086, 0.8829475928589269},
    {0.43837114678907746, 0.898794046299167},
    {0.4067366430758002, 0.9135454576426009},
    {0.37460659341591196, 0.9271838545667874},
    {0.3420201433256688, 0.9396926207859083},
    {0.30901699437494745, 0.9510565162951535},
    {0.27563735581699916, 0.9612616959383189},
    {0.24192189559966767, 0.9702957262759965},
    {0.20791169081775945, 0.9781476007338056},
    {0.17364817766693041, 0.984807753012208},
    {0.13917310096006547, 0.9902680687415704},
    {0.10452846326765346, 0.9945218953682733},
    {0.06975647374412523, 0.9975640502598242},
    {0.03489949670250108, 0.9993908270190958},
    {6.123233995736766e-17, 1},
    {-0.034899496702500955, 0.9993908270190958},
    {-0.06975647374412533, 0.9975640502598242},
    {-0.10452846326765355, 0.9945218953682733},
    {-0.13917310096006535, 0.9902680687415704},
    {-0.1736481776669303, 0.984807753012208},
    {-0.20791169081775934, 0.9781476007338057},
    {-0.24192189559966779, 0.9702957262759965},
    {-0.27563735581699905, 0.9612616959383189},
    {-0.30901699437494734, 0.9510565162951536},
    {-0.3420201433256687, 0.9396926207859084},
    {-0.37460659341591207, 0.9271838545667874},
    {-0.40673664307580026, 0.9135454576426009},
    {-0.4383711467890775, 0.8987940462991669},
    {-0.4694715627858909, 0.8829475928589269},
    {-0.4999999999999998, 0.8660254037844387},
    {-0.5299192642332048, 0.8480480961564261},
    {-0.5591929034707467, 0.8290375725550417},
    {-0.587785252292473, 0.8090169943749475},
    {-0.6156614753256583, 0.788010753606722},
    {-0.6427876096865394, 0.766044443118978},
    {-0.6691306063588582, 0.7431448254773942},
    {-0.6946583704589974, 0.7193398003386511},
    {-0.7193398003386512, 0.6946583704589971},
    {-0.743144825477394, 0.6691306063588583},
    {-0.7660444431189779, 0.6427876096865395},
    {-0.7880107536067219, 0.6156614753256584},
    {-0.8090169943749473, 0.5877852522924732},
    {-0.8290375725550416, 0.5591929034707469},
    {-0.848048096156426, 0.5299192642332049},
    {-0.8660254037844387, 0.49999999999999994},
    {-0.882947592858927, 0.4694715627858907},
    {-0.898794046299167, 0.4383711467890773},
    {-0.9135454576426008, 0.40673664307580043},
    {-0.9271838545667873, 0.37460659341591224},
    {-0.9396926207859083, 0.3420201433256689},
    {-0.9510565162951535, 0.3090169943749475},
    {-0.9612616959383189, 0.2756373558169992},
    {-0.9702957262759965, 0.24192189559966773},
    {-0.9781476007338057, 0.20791169081775931},
    {-0.984807753012208, 0.17364817766693028},
    {-0.9902680687415704, 0.13917310096006533},
    {-0.9945218953682733, 0.10452846326765373},
    {-0.9975640502598242, 0.06975647374412552},
    {-0.9993908270190958, 0.03489949670250114},
    {-1, 1.2246467991473532e-16}
};
GM_FN kf_real gm_trig(kf_real degrees,int axis) {
    int i=(int)((degrees+270)*GM_R(0.5));
    if(i>=0 && i<=225 && degrees==2*i-270) return gm_heading[i][axis];
    return axis ? GM_MATH(sin)(degrees*DEG) : GM_MATH(cos)(degrees*DEG);
}
/* JS pre-scales probes before rotation. On its lattice and during separation
 * it adds the centre after rotating. Fractional-heading probes add x first. */
GM_FN int gm_probe(gm_state *g,kf_real x,kf_real y,kf_real rot,int first,int last) {
    gm_env *env=g->env;
    kf_patch p=kf_patch_at(&g->maze,x,y);
    if(!*p.centre) return 0;
    kf_real reach=54*(GM_R(0.0055)*env->scale)+p.half;
    kf_real dx=x-p.gx,dy=y-p.gy;
    if(kf_abs(dx)>reach && (kf_abs(dy)>reach || !p.centre[dx>0?p.stride:-p.stride])) return 0;
    if(kf_abs(dy)>reach && !p.centre[dy>0?1:-1]) return 0;
    int a=gm_latticeIdx(rot);
    kf_real c=a>=0?env->latCos[a]:gm_trig(rot,0), sn=a>=0?env->latSin[a]:gm_trig(rot,1);
    for(int i=first;i<last;++i) {
        kf_real lx=env->pX[i],ly=env->pY[i];
        kf_real px=a>=0?x+(lx*c-ly*sn):(x+lx*c)-ly*sn;
        kf_real py=a>=0?y+(lx*sn+ly*c):(y+lx*sn)+ly*c;
        if(p.centre[kf_side(px-p.gx,p.half)*p.stride+kf_side(py-p.gy,p.half)]) return 1;
    }
    return 0;
}
GM_FN int gm_anySideHit(gm_state *g,kf_real x,kf_real y,kf_real rot) { return gm_probe(g,x,y,rot,0,21); }
GM_FN int gm_hitFront(gm_state *g,kf_real x,kf_real y,kf_real rot) { return gm_probe(g,x,y,rot,0,6); }
GM_FN int gm_hitRear(gm_state *g,kf_real x,kf_real y,kf_real rot) { return gm_probe(g,x,y,rot,6,11); }
GM_FN int gm_findSeparationAlreadyHit(gm_state *g,kf_real x,kf_real y,kf_real rot) {
    gm_env *env=g->env;
    int a=gm_latticeIdx(rot);
    kf_real c=a>=0?env->latCos[a]:gm_trig(rot,0), sn=a>=0?env->latSin[a]:gm_trig(rot,1);
    kf_real rx[21],ry[21];
    for(int j=0;j<21;++j) {
        kf_real lx=env->pX[j],ly=env->pY[j];
        rx[j]=lx*c-ly*sn; ry[j]=lx*sn+ly*c;
    }
    kf_patch p=kf_patch_at(&g->maze,x,y);
    for(int i=0;i<40;++i) {
        kf_real tx=x+env->sepOffX[i],ty=y+env->sepOffY[i];
        int j=0;
        for(;j<21;++j) {
            int bx=kf_side((tx+rx[j])-p.gx,p.half);
            int by=kf_side((ty+ry[j])-p.gy,p.half);
            if(p.centre[bx*p.stride+by]) break;
        }
        if(j==21) return i;
    }
    return -1;
}
GM_FN void gm_bulletStep(gm_state *g,kf_real x,kf_real y,kf_real vx,kf_real vy,int bounces) {
#ifdef GM_COUNT_WORK
    ++g->policy->bulletSteps;
#endif
    for(int s=0;s<7;++s) {
        kf_real px=x,py=y;
        x+=vx; y+=vy;
        if(gm_wallHit(g,x,y)) {
            int hitXInv=gm_wallHit(g,px-vx,py+vy);
            int hitYInv=gm_wallHit(g,px+vx,py-vy);
            if(!hitXInv || hitYInv) vx=-vx;
            if(!hitYInv || hitXInv) vy=-vy;
            x=px+vx; y=py+vy;
            ++bounces;
        }
    }
    g->bOutBounces=bounces;
    g->bOutX=x; g->bOutY=y; g->bOutVx=vx; g->bOutVy=vy;
}

GM_FN int gm_vwall(gm_state *g,int x,int y) {
    return g->maze.bands[(2*x+1)*g->maze.stride+2*y+2];
}
GM_FN int gm_hwall(gm_state *g,int x,int y) {
    return g->maze.bands[(2*x+2)*g->maze.stride+2*y+1];
}
GM_PHASE void gm_init(gm_state *g) {
    gm_env *e=g->env;
    int W=g->maze.max_x,H=g->maze.max_y;
    if (GM_WORKER==0) {
      e->W=W; e->H=H; e->N=W*H;
      e->scale=g->maze.scale; e->invScale=1/e->scale; e->halfT=g->maze.half;
      kf_real ds=GM_R(0.0055)*e->scale, ratio=e->scale/50;
      e->invDispScale=1/ds;
      e->maxTankRSq=(56*ds)*(56*ds);
      e->muzzleOffset=(e->scale*GM_R(4.5))/16;
      e->bulletFrameSpeed=GM_R(4.5)*ratio; e->bulletSubSpeed=e->bulletFrameSpeed/7;
      e->fwdStep=(4*ratio)/5; e->revStep=-(GM_R(2.5)*ratio)/5; e->eps=gm_max(GM_R(1e-9),e->scale*GM_R(1e-9));
      const kf_real probeX[]={-GM_R(30.5),-GM_R(15.25),GM_R(15.25),GM_R(30.5),-GM_R(7.5),GM_R(7.5),-GM_R(30.5),-GM_R(15.25),0,GM_R(15.25),GM_R(30.5),-GM_R(30.5),-GM_R(30.5),-GM_R(30.5),-GM_R(30.5),-GM_R(30.5),GM_R(30.5),GM_R(30.5),GM_R(30.5),GM_R(30.5),GM_R(30.5)};
      const kf_real probeY[]={-GM_R(40.5),-GM_R(40.5),-GM_R(40.5),-GM_R(40.5),-GM_R(53.28125),-GM_R(53.28125),GM_R(40.5),GM_R(40.5),GM_R(40.5),GM_R(40.5),GM_R(40.5),-27,-GM_R(13.5),0,GM_R(13.5),27,-27,-GM_R(13.5),0,GM_R(13.5),27};
      for(int i=0;i<21;++i) { e->pX[i]=ds*probeX[i]; e->pY[i]=ds*probeY[i]; }
      const kf_real d=GM_R(0.7071067811865476), ux[]={1,-1,0,0,d,d,-d,-d}, uy[]={0,0,1,-1,d,-d,d,-d};
      for(int ring=1;ring<=5;++ring) for(int i=0;i<8;++i) {
          kf_real dist=(ratio*ring)/5;
          e->sepOffX[(ring-1)*8+i]=ux[i]*dist; e->sepOffY[(ring-1)*8+i]=uy[i]*dist;
      }
    }
    GM_SYNC();
    for(int a=GM_WORKER;a<36;a+=GM_GROUP) {
        kf_real deg=kf_norm(a*GM_R(10.0));
        e->latCos[a]=gm_trig(deg,0); e->latSin[a]=gm_trig(deg,1);
        for(int m=0;m<9;++m) {
            kf_real move=m/3==2?e->fwdStep:m/3==0?e->revStep:0;
            kf_real dx=0,dy=0,rot=deg;
            for(int s=0;s<5;++s) {
                rot=kf_norm(rot+(m%3-1)*2);
                dx+=gm_trig(rot-90,0)*move; dy+=gm_trig(rot-90,1)*move;
            }
            int j=a*9+m;
            e->optDx[j]=dx; e->optDy[j]=dy; e->optRot[j]=rot;
        }
    }
  if (GM_WORKER==0) {
    // Build cell coords and adjacency CSR.
    int ePtr = 0;
    for (int cx = 0; cx < W; cx++) {
      for (int cy = 0; cy < H; cy++) {
        int c = cx * H + cy;

        g->env->cellCx[c] = (cx + GM_R(0.5)) * g->env->scale;
        g->env->cellCy[c] = (cy + GM_R(0.5)) * g->env->scale;
        g->env->adjOff[c] = ePtr;

        int openL = cx > 0 && !gm_vwall(g, cx, cy);
        int openR = cx + 1 < W && !gm_vwall(g, (cx + 1), cy);
        int openU = cy > 0 && !gm_hwall(g, cx, cy);
        int openD = cy + 1 < H && !gm_hwall(g, cx, (cy + 1));

        if (openL) { g->env->adjTo[ePtr] = (cx - 1) * H + cy; g->env->adjCost[ePtr++] = GM_R(1.0); }
        if (openR) { g->env->adjTo[ePtr] = (cx + 1) * H + cy; g->env->adjCost[ePtr++] = GM_R(1.0); }
        if (openU) { g->env->adjTo[ePtr] = cx * H + (cy - 1); g->env->adjCost[ePtr++] = GM_R(1.0); }
        if (openD) { g->env->adjTo[ePtr] = cx * H + (cy + 1); g->env->adjCost[ePtr++] = GM_R(1.0); }

        if (openL && openU && !gm_vwall(g, cx, (cy - 1)) && !gm_hwall(g, (cx - 1), cy)) {
          g->env->adjTo[ePtr] = (cx - 1) * H + (cy - 1);
          g->env->adjCost[ePtr++] = GM_R(1.4142135623730951);
        }
        if (openR && openU && !gm_vwall(g, (cx + 1), (cy - 1)) && !gm_hwall(g, (cx + 1), cy)) {
          g->env->adjTo[ePtr] = (cx + 1) * H + (cy - 1);
          g->env->adjCost[ePtr++] = GM_R(1.4142135623730951);
        }
        if (openL && openD && !gm_vwall(g, cx, (cy + 1)) && !gm_hwall(g, (cx - 1), (cy + 1))) {
          g->env->adjTo[ePtr] = (cx - 1) * H + (cy + 1);
          g->env->adjCost[ePtr++] = GM_R(1.4142135623730951);
        }
        if (openR && openD && !gm_vwall(g, (cx + 1), (cy + 1)) && !gm_hwall(g, (cx + 1), (cy + 1))) {
          g->env->adjTo[ePtr] = (cx + 1) * H + (cy + 1);
          g->env->adjCost[ePtr++] = GM_R(1.4142135623730951);
        }
      }
    }
    g->env->adjOff[g->env->N] = ePtr;

    // Reachability from me's spawn cell.
    for(int i=0;i<g->env->N;++i) g->env->reachable[i]=0;
    int startCell = gm_cellOf(g, g->me.x, g->me.y);
    /* The graph is initialized before either rays or beam flights use scratch. */
#ifdef GM_WARP
    unsigned char *q=g->shared->scratch.peel.queue;
#else
    unsigned char q[MAX_CELLS];
#endif
    int qh = 0, qt = 0;
    g->env->reachable[startCell] = 1;
    q[qt++] = startCell;
    while (qh < qt) {
      int u = q[qh++];
      int lo = g->env->adjOff[u], hi = g->env->adjOff[u + 1];
      for (int e = lo; e < hi; e++) {
        if (g->env->adjCost[e] > GM_R(1.1)) continue;
        int v = g->env->adjTo[e];
        if (!g->env->reachable[v]) {
          g->env->reachable[v] = 1;
          q[qt++] = v;
        }
      }
    }

    // Dead-end depth: 0 on cycles/hubs, 1 at entrance, higher deeper toward tip.
    for(int i=0;i<g->env->N;++i) g->env->deadEndDepth[i]=0;
#ifdef GM_WARP
    signed char *deg=g->shared->scratch.peel.degree;
    unsigned char *peeled=g->shared->scratch.peel.peeled;
    unsigned char *peelOrder=g->shared->scratch.peel.order;
    signed char *peelParent=g->shared->scratch.peel.parent;
    for(int i=0;i<g->env->N;++i) peeled[i]=0;
#else
    signed char deg[MAX_CELLS], peelParent[MAX_CELLS];
    unsigned char peeled[MAX_CELLS]={0}, peelOrder[MAX_CELLS];
#endif
    for(int i=0;i<g->env->N;++i) peelParent[i]=-1;
    int pCount = 0;
    int pqHead = 0, pqTail = 0;

    for (int u = 0; u < g->env->N; u++) {
      if (!g->env->reachable[u]) continue;
      int d = 0;
      int lo = g->env->adjOff[u], hi = g->env->adjOff[u + 1];
      for (int e = lo; e < hi; e++) {
        if (g->env->adjCost[e] < GM_R(1.1)) d++;
      }
      deg[u] = d;
      if (d <= 1) q[pqTail++] = u;
    }

    while (pqHead < pqTail) {
      int u = q[pqHead++];
      if (peeled[u]) continue;
      peeled[u] = 1;
      peelOrder[pCount++] = u;
      int lo = g->env->adjOff[u], hi = g->env->adjOff[u + 1];
      for (int e = lo; e < hi; e++) {
        if (g->env->adjCost[e] > GM_R(1.1)) continue;
        int v = g->env->adjTo[e];
        if (!peeled[v]) {
          peelParent[u] = v;
          deg[v]--;
          if (deg[v] == 1) q[pqTail++] = v;
        }
      }
    }

    for (int i = pCount - 1; i >= 0; i--) {
      int u = peelOrder[i];
      int p = peelParent[u];
      g->env->deadEndDepth[u] = p >= 0 ? g->env->deadEndDepth[p] + 1 : 0;
    }
  }
  GM_SYNC();
}

GM_FN void gm_tankStep(gm_state *g, kf_real x,kf_real y,kf_real rot,int moveIdx) {
#ifdef GM_COUNT_WORK
  ++g->policy->tankSteps;
#endif
  if (moveIdx == 4 && !gm_anySideHit(g, x, y, rot)) {
    g->outX = x;
    g->outY = y;
    g->outRot = rot;
    g->outHit = 0;
    g->outSlide = 0;
    return;
  }

  int throttle = moveIdx / 3;
  int turn = moveIdx % 3;
  int wantsMove = throttle != 1 || turn != 1;

  if (wantsMove && gm_anySideHit(g, x, y, rot)) {
    int sep = gm_findSeparationAlreadyHit(g, x, y, rot);
    if (sep >= 0) {
      x += g->env->sepOffX[sep];
      y += g->env->sepOffY[sep];
    }
  }

  kf_real oldX = x;
  kf_real oldY = y;
  kf_real oldRot = rot;

  kf_real moveSize = throttle == 2 ? g->env->fwdStep : throttle == 0 ? g->env->revStep : GM_R(0.0);
  kf_real turnSize = (turn - 1) * (TANK_TURN_SPEED / TANK_MOVE_STEPS);

  int hitSomething = 0;
  int wallSliding = 0;
  int wallTangentAxis = 0;
  int enteredCareful = 0;

  // Optimistic pass (O(1) precomputed table on 10-deg lattice).
  int aIdx = gm_latticeIdx(rot);
  if (aIdx >= 0) {
    int tIdx = aIdx * 9 + moveIdx;
    x += g->env->optDx[tIdx];
    y += g->env->optDy[tIdx];
    rot = g->env->optRot[tIdx];
  } else if (turnSize == GM_R(0.0)) {
    if (moveSize != GM_R(0.0)) {
      kf_real heading = (rot - GM_R(90.0));
      x += gm_trig(heading,0) * (moveSize * TANK_MOVE_STEPS);
      y += gm_trig(heading,1) * (moveSize * TANK_MOVE_STEPS);
    }
  } else if (moveSize == GM_R(0.0)) {
    rot = kf_norm(rot + turnSize * TANK_MOVE_STEPS);
  } else {
    for (int s = 0; s < TANK_MOVE_STEPS; s++) {
      rot = kf_norm(rot + turnSize);
      kf_real heading = (rot - GM_R(90.0));
      x += gm_trig(heading,0) * moveSize;
      y += gm_trig(heading,1) * moveSize;
    }
  }

  // Careful pass if optimistic pass collided.
  if (gm_anySideHit(g, x, y, rot)) {
    enteredCareful = 1;
    x = oldX;
    y = oldY;
    rot = oldRot;
    kf_real eps = g->env->eps;
    for (int s = 0; s < TANK_MOVE_STEPS; s++) {
      kf_real stepOldX = x;
      kf_real stepOldY = y;
      kf_real stepOldRot = rot;
      rot = kf_norm(rot + turnSize);
      if (gm_anySideHit(g, x, y, rot)) {
        int sep = gm_findSeparationAlreadyHit(g, x, y, rot);
        if (sep >= 0) {
          x += g->env->sepOffX[sep];
          y += g->env->sepOffY[sep];
          wallSliding = 1;
        } else {
          x = stepOldX;
          y = stepOldY;
          rot = stepOldRot;
          hitSomething = 1;
        }
      }
      if (moveSize != GM_R(0.0)) {
        kf_real moveOldX = x;
        kf_real moveOldY = y;
        kf_real heading = (rot - GM_R(90.0));
        kf_real dx = gm_trig(heading,0) * moveSize;
        kf_real dy = gm_trig(heading,1) * moveSize;
        x += dx;
        y += dy;
        int leadHit = moveSize > GM_R(0.0) ? gm_hitFront(g, x, y, rot) : gm_hitRear(g, x, y, rot);
        if (leadHit) {
          x = moveOldX;
          y = moveOldY;
          int xBlocked = kf_abs(dx) > eps && gm_anySideHit(g, x + dx, y, rot);
          int yBlocked = kf_abs(dy) > eps && gm_anySideHit(g, x, y + dy, rot);
          if (xBlocked != yBlocked) {
            kf_real tx = xBlocked ? GM_R(0.0) : dx;
            kf_real ty = yBlocked ? GM_R(0.0) : dy;
            kf_real normMag = xBlocked ? kf_abs(dx) : kf_abs(dy);
            kf_real remMag = gm_hypot(dx, dy);
            if (gm_hypot(tx, ty) > eps && remMag > eps) {
              kf_real inc = normMag / remMag;
              kf_real rawRet = GM_R(1.0) - SLIDE_DRAG * inc;
              kf_real ret = rawRet < SLIDE_MIN ? SLIDE_MIN : rawRet > SLIDE_MAX ? SLIDE_MAX : rawRet;
              tx *= ret;
              ty *= ret;
              x += tx;
              y += ty;
              if (gm_hypot(tx, ty) > eps) {
                wallSliding = 1;
                wallTangentAxis = xBlocked ? 2 : 1;
              } else {
                hitSomething = 1;
              }
            } else {
              hitSomething = 1;
            }
          } else {
            hitSomething = 1;
          }
        }
      }
    }
    if (wallTangentAxis != 0) {
      kf_real tangH = wallTangentAxis == 1 ? GM_R(90.0) : GM_R(0.0);
      kf_real oppH = kf_norm(tangH + GM_R(180.0));
      kf_real d1 = kf_norm(tangH - rot);
      kf_real d2 = kf_norm(oppH - rot);
      kf_real delta = kf_abs(d1) <= kf_abs(d2) ? d1 : d2;
      kf_real align = delta < -WALL_ALIGN_SPEED ? -WALL_ALIGN_SPEED
        : delta > WALL_ALIGN_SPEED ? WALL_ALIGN_SPEED : delta;
      if (kf_abs(align) >= GM_R(1e-9)) {
        kf_real newRot = kf_norm(rot + align);
        if (!gm_anySideHit(g, x, y, newRot)) {
          rot = newRot;
        }
      }
    }
  }

  // 10-degree lattice snap (already satisfied if aIdx >= 0 and optimistic pass cleared).
  if ((enteredCareful || aIdx < 0) && !hitSomething && turnSize != GM_R(0.0)) {
    kf_real offset = kf_mod(GM_R(360.0) + rot, TANK_TURN_SPEED);
    if (offset != GM_R(0.0)) {
      if (offset < TANK_TURN_SPEED * GM_R(0.5)) {
        rot = kf_norm(rot - offset);
      } else {
        rot = kf_norm(rot + (TANK_TURN_SPEED - offset));
      }
    }
  }

  g->outX = x;
  g->outY = y;
  g->outRot = rot;
  g->outHit = hitSomething;
  g->outSlide = wallSliding;
}

GM_FN int gm_pointInShape(gm_state *g, kf_real tx,kf_real ty,kf_real trot,kf_real px,kf_real py) {
  kf_real dx = px - tx;
  kf_real dy = py - ty;
  if (dx * dx + dy * dy > g->env->maxTankRSq) return 0;
  int aIdx = gm_latticeIdx(trot);
  kf_real c, sn;
  if (aIdx >= 0) {
    c = g->env->latCos[aIdx];
    sn = g->env->latSin[aIdx];
  } else {
    kf_real angle = trot;
    c = gm_trig(angle,0);
    sn = gm_trig(angle,1);
  }
  kf_real lx = (dx * c + dy * sn) * g->env->invDispScale;
  kf_real ly = (-dx * sn + dy * c) * g->env->invDispScale;
  if (lx >= -SHAPE_BW2 && lx <= SHAPE_BW2 && ly >= -SHAPE_BH2 && ly <= SHAPE_BH2) return 1;
  if (lx >= -SHAPE_BARREL_HW && lx <= SHAPE_BARREL_HW && ly >= SHAPE_BARREL_TIP_Y && ly <= GM_R(0.0)) return 1;
  return 0;
}

GM_FN int gm_wallClearShort(gm_state *g, kf_real x1,kf_real y1,kf_real x2,kf_real y2) {
  kf_real mx = GM_R(0.5) * (x1 + x2);
  kf_real my = GM_R(0.5) * (y1 + y2);
  if (gm_wallHit(g, mx, my)) return 0;
  if (gm_wallHit(g, GM_R(0.5) * (x1 + mx), GM_R(0.5) * (y1 + my))) return 0;
  if (gm_wallHit(g, GM_R(0.5) * (mx + x2), GM_R(0.5) * (my + y2))) return 0;
  return 1;
}

GM_FN int gm_hasLOS(gm_state *g, kf_real x1,kf_real y1,kf_real x2,kf_real y2) {
  kf_real dx = x2 - x1;
  kf_real dy = y2 - y1;
  kf_real dist = gm_hypot(dx, dy);
  if (dist < GM_R(1e-6)) return 1;
  kf_real step = gm_max(GM_R(1.8), gm_min(g->env->halfT * GM_R(1.5), g->env->scale * GM_R(0.085)));
  int steps = GM_MATH(ceil)(dist / step);
  kf_real sx = dx / steps;
  kf_real sy = dy / steps;
  kf_real px = x1;
  kf_real py = y1;
  for (int i = 1; i < steps; i++) {
    px += sx;
    py += sy;
    if (gm_wallHit(g, px, py)) return 0;
  }
  return 1;
}

GM_FN void gm_runDijkstra(gm_state *g, const int *seedNodes,const kf_real *seedVals,int seedCount,kf_real *outDist,int *outNext) {
  int N = g->env->N;
  for (int i = 0; i < N; i++) {
    outDist[(i)*GM_LANES] = INF;
    outNext[(i)*GM_LANES] = -1;
  }
  int * hNode = g->env->heapNode;
  kf_real * hVal = g->env->heapVal;
  int hSize = 0;

  for (int i = 0; i < seedCount; i++) {
    int u = seedNodes[(i)*GM_LANES];
    kf_real v = seedVals[(i)*GM_LANES];
    if (v < outDist[(u)*GM_LANES]) {
      outDist[(u)*GM_LANES] = v;
      int idx = hSize++;
      hNode[idx] = u;
      hVal[idx] = v;
      while (idx > 0) {
        int p = (idx - 1) >> 1;
        if (hVal[p] <= hVal[idx]) break;
        int tn = hNode[p];
        kf_real tv = hVal[p];
        hNode[p] = hNode[idx]; hVal[p] = hVal[idx];
        hNode[idx] = tn; hVal[idx] = tv;
        idx = p;
      }
    }
  }

  while (hSize > 0) {
    int u = hNode[0];
    kf_real d = hVal[0];
    hSize--;
    if (hSize > 0) {
      hNode[0] = hNode[hSize];
      hVal[0] = hVal[hSize];
      int idx = 0;
      while (1) {
        int l = (idx << 1) + 1;
        int r = l + 1;
        int best = idx;
        if (l < hSize && hVal[l] < hVal[best]) best = l;
        if (r < hSize && hVal[r] < hVal[best]) best = r;
        if (best == idx) break;
        int tn = hNode[idx];
        kf_real tv = hVal[idx];
        hNode[idx] = hNode[best]; hVal[idx] = hVal[best];
        hNode[best] = tn; hVal[best] = tv;
        idx = best;
      }
    }
    if (d > outDist[(u)*GM_LANES] + GM_R(1e-9)) continue;
    int lo = g->env->adjOff[u], hi = g->env->adjOff[u + 1];
    for (int e = lo; e < hi; e++) {
      int vNode = g->env->adjTo[e];
      kf_real nd = d + g->env->adjCost[e];
      if (nd + GM_R(1e-9) < outDist[(vNode)*GM_LANES]) {
        outDist[(vNode)*GM_LANES] = nd;
        outNext[(vNode)*GM_LANES] = u;
        int idx = hSize++;
        hNode[idx] = vNode;
        hVal[idx] = nd;
        while (idx > 0) {
          int p = (idx - 1) >> 1;
          if (hVal[p] <= hVal[idx]) break;
          int tn = hNode[p];
          kf_real tv = hVal[p];
          hNode[p] = hNode[idx]; hVal[p] = hVal[idx];
          hNode[idx] = tn; hVal[idx] = tv;
          idx = p;
        }
      }
    }
  }
}

GM_FN kf_real gm_contDist(gm_state *g, kf_real x,kf_real y,const kf_real *distArr,const int *nextArr) {
  int c = gm_cellOf(g, x, y);
  int nb = nextArr[(c)*GM_LANES];
  if (nb < 0) return distArr[(c)*GM_LANES];
  return distArr[(nb)*GM_LANES] + gm_hypot(x - g->env->cellCx[nb], y - g->env->cellCy[nb]) * g->env->invScale;
}

GM_FN void gm_precomputeBullets(gm_state *g, int horizon) {
  const gm_bullet * bl = g->bullets;
  int n = g->count < MAX_TOTAL_BULLETS ? g->count : MAX_TOTAL_BULLETS;
  if (GM_WORKER == 0) {
    g->policy->nLiveBullets = n;
    g->policy->liveBulletHoriz = horizon;
  }
  for (int i = GM_WORKER; i < n; i += GM_GROUP) {
    gm_bullet b = bl[i];
    GM_AT(g, bOwner, i) = b.owner;
    int base = GM_PATH(i,0,H_BULLET,MAX_TOTAL_BULLETS);
    kf_real x = b.x, y = b.y;
    kf_real vx = b.vx; kf_real vy = b.vy;
    int bounces = b.hasBounced ? 1 : 0;
    int life = b.life;
    GM_AT(g, bX, base) = x;
    GM_AT(g, bY, base) = y;
    GM_AT(g, bBounced, base) = bounces > 0 ? 1 : 0;
    GM_AT(g, bAlive, base) = life > 0 ? 1 : 0;
    for (int t = 1; t < horizon; t++) {
      if (life <= 0) {
        GM_AT(g, bAlive, GM_PATH(i,t,H_BULLET,MAX_TOTAL_BULLETS)) = 0;
        continue;
      }
      if (vx != GM_R(0.0) || vy != GM_R(0.0)) {
        gm_bulletStep(g, x, y, vx, vy, bounces);
        x = g->bOutX;
        y = g->bOutY;
        vx = g->bOutVx;
        vy = g->bOutVy;
        bounces = g->bOutBounces;
      }
      GM_AT(g, bX, GM_PATH(i,t,H_BULLET,MAX_TOTAL_BULLETS)) = x;
      GM_AT(g, bY, GM_PATH(i,t,H_BULLET,MAX_TOTAL_BULLETS)) = y;
      GM_AT(g, bBounced, GM_PATH(i,t,H_BULLET,MAX_TOTAL_BULLETS)) = bounces > 0 ? 1 : 0;
      GM_AT(g, bAlive, GM_PATH(i,t,H_BULLET,MAX_TOTAL_BULLETS)) = 1;
      life--;
    }
  }
  GM_SYNC();
}

GM_FN kf_real gm_checkLiveBulletsAt(gm_state *g, kf_real x,kf_real y,kf_real rot,int t,int ownerToCheck,kf_real dangerScale) {
  kf_real risk = GM_R(0.0);
  int n = g->policy->nLiveBullets;
  if (n == 0 || t >= g->policy->liveBulletHoriz) return GM_R(0.0);
  kf_real rMaxSq = g->env->maxTankRSq;
  kf_real dangerR = GM_R(0.72) * g->env->scale;
  kf_real dangerRSq = dangerR * dangerR;
  kf_real invS = g->env->invScale;
  kf_real cosVal = GM_R(0.0), sinVal = GM_R(0.0);
    int trigReady = 0;

  for (int i = 0; i < n; i++) {
    int idx = GM_PATH(i,t,H_BULLET,MAX_TOTAL_BULLETS);
    if (!GM_AT(g, bAlive, idx)) continue;
    if (GM_AT(g, bOwner, i) == ownerToCheck && !GM_AT(g, bBounced, idx)) continue;
    kf_real dx = GM_AT(g, bX, idx) - x;
    kf_real dy = GM_AT(g, bY, idx) - y;
    kf_real d2 = dx * dx + dy * dy;
    if (d2 <= rMaxSq) {
      if (!trigReady) {
        int aIdx = gm_latticeIdx(rot);
        if (aIdx >= 0) {
          cosVal = g->env->latCos[aIdx];
          sinVal = g->env->latSin[aIdx];
        } else {
          kf_real angle = rot;
          cosVal = gm_trig(angle,0);
          sinVal = gm_trig(angle,1);
        }
        trigReady = 1;
      }
      kf_real lx = (dx * cosVal + dy * sinVal) * g->env->invDispScale;
      kf_real ly = (-dx * sinVal + dy * cosVal) * g->env->invDispScale;
      if (
        (lx >= -SHAPE_BW2 && lx <= SHAPE_BW2 && ly >= -SHAPE_BH2 && ly <= SHAPE_BH2) ||
        (lx >= -SHAPE_BARREL_HW && lx <= SHAPE_BARREL_HW && ly >= SHAPE_BARREL_TIP_Y && ly <= GM_R(0.0))
      ) {
        return -GM_R(1.0);
      }
    }
    if (dangerScale > GM_R(0.0) && d2 < dangerRSq) {
      if (gm_wallClearShort(g, x, y, GM_AT(g, bX, idx), GM_AT(g, bY, idx))) {
        kf_real dCells = GM_MATH(sqrt)(d2) * invS;
        kf_real margin = dCells > GM_R(0.28) ? dCells - GM_R(0.28) : GM_R(0.0);
        kf_real pen = GM_R(0.44) - (margin < GM_R(0.44) ? margin : GM_R(0.44));
        risk += pen * pen * dangerScale;
      }
    }
  }
  return risk;
}

GM_FN kf_real gm_liveBulletClearanceAt(gm_state *g, kf_real x,kf_real y,kf_real rot,int t) {
  int n = g->policy->nLiveBullets;
  if (n == 0 || t >= g->policy->liveBulletHoriz) return GM_R(8.0);
  kf_real rMaxSq = g->env->maxTankRSq;
  kf_real invS = g->env->invScale;
  kf_real minD = GM_R(8.0);
  kf_real cosVal = GM_R(0.0), sinVal = GM_R(0.0);
    int trigReady = 0;

  for (int i = 0; i < n; i++) {
    int idx = GM_PATH(i,t,H_BULLET,MAX_TOTAL_BULLETS);
    if (!GM_AT(g, bAlive, idx)) continue;
    if (GM_AT(g, bOwner, i) == g->mySeat && !GM_AT(g, bBounced, idx)) continue;
    kf_real dx = GM_AT(g, bX, idx) - x;
    kf_real dy = GM_AT(g, bY, idx) - y;
    kf_real d2 = dx * dx + dy * dy;
    if (d2 <= rMaxSq) {
      if (!trigReady) {
        int aIdx = gm_latticeIdx(rot);
        if (aIdx >= 0) {
          cosVal = g->env->latCos[aIdx];
          sinVal = g->env->latSin[aIdx];
        } else {
          kf_real angle = rot;
          cosVal = gm_trig(angle,0);
          sinVal = gm_trig(angle,1);
        }
        trigReady = 1;
      }
      kf_real lx = (dx * cosVal + dy * sinVal) * g->env->invDispScale;
      kf_real ly = (-dx * sinVal + dy * cosVal) * g->env->invDispScale;
      if (
        (lx >= -SHAPE_BW2 && lx <= SHAPE_BW2 && ly >= -SHAPE_BH2 && ly <= SHAPE_BH2) ||
        (lx >= -SHAPE_BARREL_HW && lx <= SHAPE_BARREL_HW && ly >= SHAPE_BARREL_TIP_Y && ly <= GM_R(0.0))
      ) {
        return -GM_R(1.0);
      }
    }
    kf_real dCells = GM_MATH(sqrt)(d2) * invS;
    if (dCells < minD) {
      if (dCells > GM_R(1.0) || gm_wallClearShort(g, x, y, GM_AT(g, bX, idx), GM_AT(g, bY, idx))) {
        minD = dCells;
      }
    }
  }
  return minD;
}

GM_FN int gm_hunterMoveFor(gm_state *g, kf_real hx,kf_real hy,kf_real hrot,kf_real tx,kf_real ty) {
  kf_real ang = kf_norm(GM_MATH(atan2)(ty - hy, tx - hx) * RAD2DEG + GM_R(90.0));
  kf_real err = kf_norm(ang - hrot);
  int turn = err > GM_R(5.0) ? 2 : err < -GM_R(5.0) ? 0 : 1;
  int throttle = kf_abs(err) <= GM_R(75.0) ? 2 : 1;
  return throttle * 3 + turn;
}

/* Continue, hunt, stay, three driving responses, and peek-back. */
GM_FN void gm_precomputeOppResponses(gm_state *g, kf_real distNowCells) {
  kf_real ox0 = g->opp.x;
  kf_real oy0 = g->opp.y;
  kf_real orot0 = g->opp.rotation;
  kf_real myX = g->me.x;
  kf_real myY = g->me.y;
  int lastM = g->memory->oppLastMove;
  int revLastM = MOVE_REVERSE_MAP[lastM];

  // Pick deduplicated constant fallback moves for r=3,4,5.
  if (GM_WORKER == 0) {
    GM_AT(g, oppRespMoves, 0) = lastM;
    GM_AT(g, oppRespMoves, 1) = -1; // closed-loop oppHunter
    GM_AT(g, oppRespMoves, 2) = 4;  // stay
    const int pool[] = {7, 6, 8, 1, 0, 2};
    int slot = 3;
    for (int i = 0; i < 6 && slot < 6; i++) {
      int cand = pool[i];
      if (cand != lastM && cand != 4) {
        GM_AT(g, oppRespMoves, slot++) = cand;
      }
    }
    GM_AT(g, oppRespMoves, 6) = -2; // peek-back (or reverse if lastM==4)

    g->policy->totalOppWeight = GM_R(0.0);
    g->policy->aliveOppWeight = GM_R(0.0);
  }
  GM_SYNC();
  for (int r = GM_WORKER; r < N_OPP_RESP; r += GM_GROUP) {
    int base = r * H_OPP;
    kf_real x = ox0, y = oy0;
    kf_real rot = orot0;
    GM_RESPONSE(g, oppX, base) = x;
    GM_RESPONSE(g, oppY, base) = y;
    GM_RESPONSE(g, oppRot, base) = rot;
    if (r == 1) {
      kf_real heading0 = (rot - GM_R(90.0));
      GM_AT(g, oppHunterMuzX, 0) = x + gm_trig(heading0,0) * g->env->muzzleOffset;
      GM_AT(g, oppHunterMuzY, 0) = y + gm_trig(heading0,1) * g->env->muzzleOffset;
    }
    int deadT = 999;
    int earlyHits = 0;

    for (int t = 1; t < H_OPP; t++) {
      int m;
      if (r == 1) {
        m = gm_hunterMoveFor(g, x, y, rot, myX, myY);
      } else if (r == 6) {
        m = lastM == 4 ? 1 : (t <= 4 ? lastM : revLastM);
      } else {
        m = GM_AT(g, oppRespMoves, r);
      }
      gm_tankStep(g, x, y, rot, m);
      x = g->outX;
      y = g->outY;
      rot = g->outRot;
      if (t <= 14 && g->outHit) earlyHits++;
      GM_RESPONSE(g, oppX, base + t) = x;
      GM_RESPONSE(g, oppY, base + t) = y;
      GM_RESPONSE(g, oppRot, base + t) = rot;

      if (r == 1) {
        kf_real heading = (rot - GM_R(90.0));
        GM_AT(g, oppHunterMuzX, t) = x + gm_trig(heading,0) * g->env->muzzleOffset;
        GM_AT(g, oppHunterMuzY, t) = y + gm_trig(heading,1) * g->env->muzzleOffset;
      }

      if (deadT == 999 && g->policy->nLiveBullets > 0) {
        if (gm_checkLiveBulletsAt(g, x, y, rot, t, g->oppSeat, GM_R(0.0)) < GM_R(0.0)) {
          deadT = t;
        }
      }
    }

    GM_AT(g, oppOldDeathT, r) = deadT;

    kf_real w;
    if (r == 0) {
      w = g->memory->oppMoveStreak >= 3 ? GM_R(2.5) : GM_R(2.0);
    } else if (r == 1) {
      w = distNowCells <= GM_R(2.8) ? GM_R(2.4) : GM_R(1.5);
    } else if (r == 2) {
      w = GM_R(1.3);
    } else if (r == 6) {
      w = GM_R(1.35);
    } else {
      w = GM_R(1.1);
    }
    if (earlyHits >= 9 && r >= 3) w *= GM_R(0.45);

    GM_AT(g, oppWeight, r) = w;
#ifndef GM_WARP
    g->policy->totalOppWeight += w;
    if (deadT==999) g->policy->aliveOppWeight += w;
#endif
  }
#ifdef GM_WARP
  GM_SYNC();
  if (GM_WORKER == 0) {
    // The serial accumulation order matters at the shot thresholds.
    for (int r=0; r<N_OPP_RESP; ++r) {
      kf_real w=GM_AT(g, oppWeight, r);
      g->policy->totalOppWeight += w;
      if (GM_AT(g, oppOldDeathT, r)==999) g->policy->aliveOppWeight += w;
    }
  }
  GM_SYNC();
#endif
}

GM_FN void gm_addPhantomShot(gm_state *g, kf_real px,kf_real py,kf_real prot,int spawnFrame,kf_real weight) {
  if (g->policy->nPhantom >= MAX_PHANTOM) return;
  int firstMoveT = spawnFrame + 1;
  if (firstMoveT >= H_PHANTOM) return;
  for (int u = 0; u < g->policy->nPhantom; u++) {
    if (GM_AT(g, phUsedT, u) == firstMoveT && kf_abs(kf_norm(prot - GM_AT(g, phUsedRot, u))) < GM_R(3.0)) {
      return;
    }
  }
  int pIdx = g->policy->nPhantom++;
  GM_AT(g, phUsedRot, pIdx) = prot;
  GM_AT(g, phUsedT, pIdx) = firstMoveT;
  GM_AT(g, phWeight, pIdx) = weight;
  // Frame zero is inactive for every phantom trajectory.
  int origin=GM_PATH(pIdx,0,H_PHANTOM,MAX_PHANTOM);
  GM_AT(g,phX,origin)=px;
  GM_AT(g,phY,origin)=py;
}
GM_FN void gm_tracePhantom(gm_state *g,int pIdx) {
  int origin=GM_PATH(pIdx,0,H_PHANTOM,MAX_PHANTOM);
  kf_real px=GM_AT(g,phX,origin), py=GM_AT(g,phY,origin);
  kf_real prot=GM_AT(g,phUsedRot,pIdx);
  int firstMoveT=GM_AT(g,phUsedT,pIdx);
  kf_real heading = (prot - GM_R(90.0));
  kf_real c = gm_trig(heading,0);
  kf_real sn = gm_trig(heading,1);
  kf_real bx = px + c * g->env->muzzleOffset;
  kf_real by = py + sn * g->env->muzzleOffset;
  kf_real bvx = c * g->env->bulletSubSpeed;
  kf_real bvy = sn * g->env->bulletSubSpeed;
  int bounces = 0;

  for (int t = 0; t < H_PHANTOM; t++) {
    if (t < firstMoveT) {
      GM_AT(g, phActive, GM_PATH(pIdx,t,H_PHANTOM,MAX_PHANTOM)) = 0;
      continue;
    }
    gm_bulletStep(g, bx, by, bvx, bvy, bounces);
    bx = g->bOutX;
    by = g->bOutY;
    bvx = g->bOutVx;
    bvy = g->bOutVy;
    bounces = g->bOutBounces;
    GM_AT(g, phX, GM_PATH(pIdx,t,H_PHANTOM,MAX_PHANTOM)) = bx;
    GM_AT(g, phY, GM_PATH(pIdx,t,H_PHANTOM,MAX_PHANTOM)) = by;
    GM_AT(g, phActive, GM_PATH(pIdx,t,H_PHANTOM,MAX_PHANTOM)) = 1;
  }
}

GM_FN void gm_precomputePhantomShots(gm_state *g, int oppBulletsCount,kf_real distNowCells) {
  g->policy->nPhantom = 0;
  if (!g->opp.alive || oppBulletsCount >= MAX_BULLETS) return;

  int spawnT = g->memory->oppFiredLastFrame ? 2 : 1; // world frame where bullet spawns
  int cBase = 0 * H_OPP;
  int hBase = 1 * H_OPP;
  int sBase = 2 * H_OPP;

  // 0. Continuing opponent move fires immediately.
  gm_addPhantomShot(g, GM_RESPONSE(g, oppX, cBase + spawnT), GM_RESPONSE(g, oppY, cBase + spawnT), GM_RESPONSE(g, oppRot, cBase + spawnT), spawnT, GM_R(1.0));
  // 1. Aggressive hunter move fires immediately.
  gm_addPhantomShot(g, GM_RESPONSE(g, oppX, hBase + spawnT), GM_RESPONSE(g, oppY, hBase + spawnT), GM_RESPONSE(g, oppRot, hBase + spawnT), spawnT, GM_R(0.92));
  // 2. Stop-and-shoot pose when close (catches Hybrid/Neon 3 stop-pop action 9).
  if (distNowCells <= GM_R(2.4)) {
    gm_addPhantomShot(g, GM_RESPONSE(g, oppX, sBase + spawnT), GM_RESPONSE(g, oppY, sBase + spawnT), GM_RESPONSE(g, oppRot, sBase + spawnT), spawnT, GM_R(0.68));
  }
  // 3. Delayed hunter drive-and-snap shot (first frame k in spawnT+1..spawnT+5 where hunter aligns onto me).
  if (distNowCells <= GM_R(3.2)) {
    int maxK = gm_min(H_OPP - 1, spawnT + 5);
    for (int k = spawnT + 1; k <= maxK; k++) {
      kf_real hx = GM_RESPONSE(g, oppX, hBase + k), hy = GM_RESPONSE(g, oppY, hBase + k);
      kf_real hrot = GM_RESPONSE(g, oppRot, hBase + k);
      kf_real angToMe = kf_norm(GM_MATH(atan2)(g->me.y - hy, g->me.x - hx) * RAD2DEG + GM_R(90.0));
      if (kf_abs(kf_norm(angToMe - hrot)) <= GM_R(13.0)) {
        gm_addPhantomShot(g, hx, hy, hrot, k, GM_R(0.88));
        break;
      }
    }
  }
}

GM_PHASE void gm_buildTacticalField(gm_state *g) {
  int N = g->env->N;
  int W = g->env->W;
  int H = g->env->H;

  // 1. Update lazy maze distance to oppCell.
  int oCell = gm_cellOf(g, g->opp.x, g->opp.y);
  int oppCellChanged = GM_WORKER==0 && oCell != g->policy->cachedOppCell;
  if (GM_WORKER==0 && oppCellChanged) {
    g->policy->cachedOppCell = oCell;
    GM_AT(g, dijkSeeds, 0) = oCell;
    GM_AT(g, dijkVals, 0) = GM_R(0.0);
    gm_runDijkstra(g, GM_COLUMN(g, dijkSeeds), GM_COLUMN(g, dijkVals), 1, GM_COLUMN(g, oppDist), GM_COLUMN(g, oppNext));
  }

  // 2. Rebuild inverse rays only when opp moved >= 0.22 cells, cell changed, stall mode flipped, or >= 4 frames elapsed.
  int stallMode = g->memory->stallTimer >= 75 ? 1 : 0;
  int needRebuild=0;
  if (GM_WORKER==0) {
    kf_real oppMoved = gm_hypot(g->opp.x - g->policy->cachedRayOppX, g->opp.y - g->policy->cachedRayOppY);
    needRebuild = oppCellChanged
      || oppMoved >= GM_R(0.22) * g->env->scale
      || (g->memory->roundFrame - g->policy->cachedRayFrame) >= 4
      || stallMode != g->policy->cachedStallMode;
  }
  if (!GM_FROM0(needRebuild)) return;
  if (GM_WORKER==0) {
    g->policy->cachedRayOppX = g->opp.x;
    g->policy->cachedRayOppY = g->opp.y;
    g->policy->cachedRayFrame = g->memory->roundFrame;
    g->policy->cachedStallMode = stallMode;
  }
  for (int i=GM_WORKER; i<N; i+=GM_GROUP) GM_AT(g, shotScore, i)=GM_R(0.0);
  for (int i=GM_WORKER; i<N; i+=GM_GROUP) GM_AT(g, bankScore, i)=GM_R(0.0);
  for (int i=GM_WORKER; i<N; i+=GM_GROUP) GM_AT(g, losCell, i)=0;
  for (int i=GM_WORKER; i<N * AIM_BINS; i+=GM_GROUP) GM_AT(g, cellAimHist, i)=GM_R(0.0);
  for (int i=GM_WORKER; i<N; i+=GM_GROUP) GM_AT(g, rayStamp, i)=0;

  kf_real subSpeed = g->env->bulletFrameSpeed * GM_R(0.5);
  kf_real invSubSpeed = GM_R(1.0) / subSpeed;
  kf_real muzOff = g->env->muzzleOffset;
  kf_real invS = g->env->invScale;

  // 54 rays from current opp + 18 rays from predicted oppHunter at t=12 (72 rays total).
  int predBase = 1 * H_OPP;
  kf_real predOx = GM_RESPONSE(g, oppX, predBase + 12);
  kf_real predOy = GM_RESPONSE(g, oppY, predBase + 12);

  int totalRays = 72;
  GM_SYNC();
  for (int batch=0;batch<totalRays;batch+=GM_GROUP) {
#ifdef GM_WARP
    for(int c=0;c<N;++c) g->shared->scratch.rayEvent[c][GM_WORKER]=0;
#endif
    int r=batch+GM_WORKER;
    if(r<totalRays) {
    int isPred = r >= 54;
    kf_real ox = isPred ? predOx : g->opp.x;
    kf_real oy = isPred ? predOy : g->opp.y;
#ifndef GM_WARP
    kf_real rayWeight = isPred ? GM_R(0.65) : GM_R(1.0);
    int stamp = r + 1;
#endif
    kf_real vx = gm_ray_dir[r][0] * subSpeed;
    kf_real vy = gm_ray_dir[r][1] * subSpeed;
    kf_real initialVx=vx, initialVy=vy;
    kf_real x = ox;
    kf_real y = oy;
    int bounces = 0;

    for (int f = 1; f <= 34; f++) {
      for (int s = 0; s < 2; s++) {
        kf_real px = x, py = y;
        x += vx;
        y += vy;
        if (gm_wallHit(g, x, y)) {
          bounces++;
          int hitXInv = gm_wallHit(g, px - vx, py + vy);
          int hitYInv = gm_wallHit(g, px + vx, py - vy);
          if (hitXInv && !hitYInv) vy = -vy;
          else if (hitYInv && !hitXInv) vx = -vx;
          else { vx = -vx; vy = -vy; }
          x = px + vx;
          y = py + vy;
          if (bounces > 2) break;
        }
      }
      if (bounces > 2) break;
      if (f < 3) continue;

      kf_real sx = x + vx * invSubSpeed * muzOff;
      kf_real sy = y + vy * invSubSpeed * muzOff;
      if (gm_wallHit(g, sx, sy)) continue;
      int cx = GM_MATH(floor)(sx * invS);
      int cy = GM_MATH(floor)(sy * invS);
      if (cx < 0 || cx >= W || cy < 0 || cy >= H) continue;
      int ci = cx * H + cy;
      if (!g->env->reachable[ci]) continue;
      int signs=(vx!=initialVx) + 2*(vy!=initialVy);
      int bin=gm_ray_bin[gm_scale_class[W-1][H-1]][r][signs];
#ifdef GM_WARP
      // One first visit per (cell, ray). Publish without cross-lane atomics.
      unsigned short *event=&g->shared->scratch.rayEvent[ci][GM_WORKER];
      if(!*event) *event=f | (bounces<<6) | (bin<<8);
#else
      if (GM_AT(g, rayStamp, ci) == stamp) continue;
      GM_AT(g, rayStamp, ci) = stamp;

      kf_real bMult = bounces == 0 ? GM_R(1.0) : bounces == 1 ? GM_R(0.85) : GM_R(0.35);
      kf_real w = rayWeight * bMult * gm_ray_decay[f];
      GM_AT(g, shotScore, ci) += w;
      if (bounces == 0 && !isPred) GM_AT(g, losCell, ci) = 1;
      if (bounces == 1) GM_AT(g, bankScore, ci) += w;

      GM_AT(g, cellAimHist, ci * AIM_BINS + bin) += w;
#endif
    }
    }
#ifdef GM_WARP
    GM_SYNC();
    // A lane owns a cell and accumulates its hits in serial ray order.
    for(int ci=GM_WORKER;ci<N;ci+=32) {
      for(int j=0;j<32 && batch+j<totalRays;++j) {
        int event=g->shared->scratch.rayEvent[ci][j];
        if(!event) continue;
        int f=event&63, bounces=(event>>6)&3, bin=event>>8;
        kf_real bMult=bounces==0 ? GM_R(1.0) : bounces==1 ? GM_R(0.85) : GM_R(0.35);
        kf_real w=(batch+j>=54 ? GM_R(0.65) : GM_R(1.0))*bMult*gm_ray_decay[f];
        GM_AT(g,shotScore,ci)+=w;
        if(bounces==0 && batch+j<54) GM_AT(g,losCell,ci)=1;
        if(bounces==1) GM_AT(g,bankScore,ci)+=w;
        GM_AT(g,cellAimHist,ci*AIM_BINS+bin)+=w;
      }
    }
    GM_SYNC();
#endif
  }
  for(int c=GM_WORKER;c<N;c+=GM_GROUP) {
    if(GM_AT(g,shotScore,c)>0) {
      int bestB = 0;
      kf_real bestV = -GM_R(1.0);
      int base = c * AIM_BINS;
      for (int b = 0; b < AIM_BINS; b++) {
        if (GM_AT(g, cellAimHist, base + b) > bestV) {
          bestV = GM_AT(g, cellAimHist, base + b);
          bestB = b;
        }
      }
      GM_AT(g, cellHasAim, c) = bestV > GM_R(0.0) ? 1 : 0;
      GM_AT(g, cellBestAimDeg, c) = kf_norm(((bestB + GM_R(0.5)) / AIM_BINS) * GM_R(360.0));
    } else GM_AT(g,cellHasAim,c)=0;
  }
  GM_SYNC();
  if(GM_WORKER==0) {
    g->policy->maxShotScore = GM_R(0.0);
    int bestCover1=-1, bestCover2=-1, bestCover3=-1;
    kf_real bestCv1 = GM_R(0.0), bestCv2 = GM_R(0.0);
    kf_real bestCv3 = GM_R(0.0);

    for (int c = 0; c < N; c++) {
      kf_real sc = GM_AT(g, shotScore, c);
      if (sc > g->policy->maxShotScore) g->policy->maxShotScore = sc;
      if (sc > GM_R(0.0)) {
        // Track top 3 non-dead-end 1-bounce ambush cells near opponent (<= 3.4 cells).
        if (!GM_AT(g, losCell, c) && GM_AT(g, bankScore, c) > GM_R(0.0) && g->env->deadEndDepth[c] == 0 && GM_AT(g, oppDist, c) <= GM_R(3.4)) {
          kf_real val = GM_AT(g, bankScore, c);
          if (val > bestCv1) {
            bestCv3 = bestCv2; bestCover3 = bestCover2;
            bestCv2 = bestCv1; bestCover2 = bestCover1;
            bestCv1 = val; bestCover1 = c;
          } else if (val > bestCv2) {
            bestCv3 = bestCv2; bestCover3 = bestCover2;
            bestCv2 = val; bestCover2 = c;
          } else if (val > bestCv3) {
            bestCv3 = val; bestCover3 = c;
          }
        }
      }
    }

    // 3. Build crisp navigation potential: always seed oppCell at 0.0 (no giant flat plateau!),
    // plus at most 3 high-value 1-bounce ambush cells when not stalling.
    int sCount = 0;
    GM_AT(g, dijkSeeds, sCount) = oCell;
    GM_AT(g, dijkVals, sCount) = GM_R(0.0);
    sCount++;

    if (stallMode == 0 && g->policy->maxShotScore > GM_R(0.0)) {
      const int cands[] = {bestCover1, bestCover2, bestCover3};
      for (int i = 0; i < 3; i++) {
        int c = cands[i];
        if (c >= 0 && c != oCell && GM_AT(g, shotScore, c) >= GM_R(0.65) * g->policy->maxShotScore) {
          kf_real rel = GM_AT(g, shotScore, c) / g->policy->maxShotScore;
          GM_AT(g, dijkSeeds, sCount) = c;
          GM_AT(g, dijkVals, sCount) = GM_R(0.45) + (GM_R(1.0) - gm_min(GM_R(1.0), rel)) * GM_R(0.65);
          sCount++;
        }
      }
    }
    gm_runDijkstra(g, GM_COLUMN(g, dijkSeeds), GM_COLUMN(g, dijkVals), sCount, GM_COLUMN(g, navDist), GM_COLUMN(g, navNext));
  }
  GM_SYNC();
}

GM_FN void gm_simShot(gm_state *g, kf_real px,kf_real py,kf_real prot,int maxFrames,kf_real *outX,kf_real *outY,unsigned char *outBounces,int outOffset,int stride) {
  kf_real heading = (prot - GM_R(90.0));
  kf_real c = gm_trig(heading,0);
  kf_real sn = gm_trig(heading,1);
  kf_real x = px + c * g->env->muzzleOffset;
  kf_real y = py + sn * g->env->muzzleOffset;
  kf_real vx = c * g->env->bulletSubSpeed;
  kf_real vy = sn * g->env->bulletSubSpeed;
  int bounces = 0;
  outX[outOffset] = x;
  outY[outOffset] = y;
  outBounces[outOffset] = 0;
  for (int f = 1; f < maxFrames; f++) {
    gm_bulletStep(g, x, y, vx, vy, bounces);
    x = g->bOutX;
    y = g->bOutY;
    vx = g->bOutVx;
    vy = g->bOutVy;
    bounces = g->bOutBounces;
    outX[outOffset + f*stride] = x;
    outY[outOffset + f*stride] = y;
    outBounces[outOffset + f*stride] = bounces < 255 ? bounces : 255;
  }
}

GM_FN gm_shot_eval gm_evaluateShot(gm_state *g, const kf_real *shotX,const kf_real *shotY,const unsigned char *shotBounces,int shotOff,int stride,int fireFrame,int maxFlight,kf_real shooterX,kf_real shooterY,kf_real shooterRot) {
  kf_real rMaxSq = g->env->maxTankRSq;
  kf_real closeSelfSq = (GM_R(0.54) * g->env->scale) * (GM_R(0.54) * g->env->scale);

  kf_real rawGain = GM_R(0.0);
  kf_real newKillMass = GM_R(0.0);
  int minHitT = 999;
  int maxNewDeathT = 0;
  int hitBounces = 99;
  int hitCont = 0;
  int hitHunter = 0;
  int hitStay = 0;
  int selfBounceEarly = 0;
  int selfReboundClose = 0;

  // Detect close-wall corridor rebound returning back toward shooter's own tile
  // (allows clean angled 1-bounce bank shots that travel away from shooter).
  int firstBounceF = 999;
  kf_real prevD2 = INF;
  int selfLim = gm_min(22, maxFlight - 1);
  for (int f = 1; f <= selfLim; f++) {
    kf_real bx = shotX[shotOff + f*stride], by = shotY[shotOff + f*stride];
    kf_real dx = bx - shooterX, dy = by - shooterY;
    kf_real d2 = dx * dx + dy * dy;
    if (shotBounces[shotOff + f*stride] > 0) {
      if (firstBounceF == 999) firstBounceF = f;
      if (f <= 6 && d2 <= rMaxSq && gm_pointInShape(g, shooterX, shooterY, shooterRot, bx, by)) {
        selfBounceEarly = 1;
        selfReboundClose = 1;
        break;
      }
      if (firstBounceF <= 8 && f >= firstBounceF + 2 && d2 < prevD2 && d2 <= closeSelfSq && gm_wallClearShort(g, shooterX, shooterY, bx, by)) {
        selfReboundClose = 1;
      }
    }
    prevD2 = d2;
  }

  for (int r = 0; r < N_OPP_RESP; r++) {
    int oBase = r * H_OPP;
    int tOld = GM_AT(g, oppOldDeathT, r);
    kf_real w = GM_AT(g, oppWeight, r);
    int tHit = 999;
    int bAtHit = 0;

    for (int f = 1; f < maxFlight; f++) {
      int tWorld = fireFrame + 1 + f;
      int oT = tWorld < H_OPP ? tWorld : H_OPP - 1;
      kf_real bx = shotX[shotOff + f*stride];
      kf_real by = shotY[shotOff + f*stride];
      kf_real ox = GM_RESPONSE(g, oppX, oBase + oT);
      kf_real oy = GM_RESPONSE(g, oppY, oBase + oT);
      kf_real dx = bx - ox;
      kf_real dy = by - oy;
      if (dx * dx + dy * dy <= rMaxSq) {
        if (gm_pointInShape(g, ox, oy, GM_RESPONSE(g, oppRot, oBase + oT), bx, by)) {
          tHit = f;
          bAtHit = shotBounces[shotOff + f*stride];
          break;
        }
      }
    }

    if (tHit < 999) {
      int totalDelay = fireFrame + tHit;
      kf_real bMult = bAtHit == 0 ? GM_R(1.0) : bAtHit == 1 ? GM_R(0.78) : GM_R(0.42);
      kf_real svNew = bMult * gm_flight_decay[totalDelay>2 ? totalDelay-2 : 0];
      if (tHit < minHitT) {
        minHitT = tHit;
        hitBounces = bAtHit;
      }
      if (r == 0) hitCont = 1;
      else if (r == 1) hitHunter = 1;
      else if (r == 2) hitStay = 1;

      if (tOld == 999) {
        rawGain += w * svNew;
        newKillMass += w;
        if (totalDelay > maxNewDeathT) maxNewDeathT = totalDelay;
      } else if (totalDelay + 5 < tOld) {
        kf_real svOld = gm_flight_decay[tOld>2 ? tOld-2 : 0];
        rawGain += GM_R(0.25) * w * gm_max(GM_R(0.0), svNew - svOld);
      }
    }
  }

  // If direct shot kills opponent strictly before the close wall bounce, it is consumed on impact.
  if (selfReboundClose && !selfBounceEarly && hitBounces == 0 && minHitT < firstBounceF && (hitCont || hitHunter || hitStay)) {
    selfReboundClose = 0;
  }

  kf_real cov = g->policy->aliveOppWeight > GM_R(1e-6) ? newKillMass / g->policy->aliveOppWeight : GM_R(0.0);
  kf_real weightedScore = g->policy->totalOppWeight > GM_R(1e-6) ? rawGain / g->policy->totalOppWeight : GM_R(0.0);
  int isCheckmate = g->policy->aliveOppWeight > GM_R(1e-6)
    && newKillMass >= g->policy->aliveOppWeight - GM_R(1e-5)
    && maxNewDeathT <= 26
    && (newKillMass >= GM_R(0.15) * g->policy->totalOppWeight || maxNewDeathT <= 18);
  int isPointBlank = hitBounces == 0 && (
    (minHitT <= 4 && (hitCont || hitHunter || hitStay)) ||
    (minHitT <= 10 && (hitCont || hitHunter) && cov >= GM_R(0.30))
  );
  int isFastDirect = minHitT <= 16 && hitBounces == 0 && ((hitCont && hitHunter) || (hitCont && hitStay) || cov >= GM_R(0.45));
  int isFastBank = minHitT <= 22 && hitBounces == 1 && cov >= GM_R(0.45) && (hitCont || hitHunter) && hitStay;

  gm_shot_eval eval;
  eval.weightedScore = weightedScore;
  eval.cov = cov;
  eval.isCheckmate = isCheckmate;
  eval.isPointBlank = isPointBlank;
  eval.isFastDirect = isFastDirect;
  eval.isFastBank = isFastBank;
  eval.minHitT = minHitT;
  eval.maxNewDeathT = maxNewDeathT;
  eval.hitBounces = hitBounces;
  eval.hitCont = hitCont;
  eval.hitHunter = hitHunter;
  eval.hitStay = hitStay;
  eval.selfBounceEarly = selfBounceEarly;
  eval.selfReboundClose = selfReboundClose;
  return eval;
}

typedef struct { kf_real mx,my,mrot,bestAngle,bestQuality,topQ1,topQ2; int bestTurnFrames,topA1,topA2; } gm_sweep_rank;

GM_FN void gm_rankAngle(gm_sweep_rank *rank,int idx,kf_real deg,int turnFrames,kf_real eff) {
  if (eff > rank->bestQuality) {
    rank->bestQuality = eff;
    rank->bestAngle = deg;
    rank->bestTurnFrames = turnFrames;
  }
  if (eff > rank->topQ1) {
    rank->topQ2 = rank->topQ1; rank->topA2 = rank->topA1;
    rank->topQ1 = eff; rank->topA1 = idx;
  } else if (eff > rank->topQ2) {
    rank->topQ2 = eff; rank->topA2 = idx;
  }
}
GM_FN void gm_testAngleIdx(gm_state *g, int a,gm_sweep_rank *rank) {
  int idx = a % 36;
  if (idx < 0) idx += 36;
  if (GM_BEAM(g, sweepTested, idx)) return;
  GM_BEAM(g, sweepTested, idx) = 1;

  kf_real deg = kf_norm(idx * GM_R(10.0));
  int turnFrames = GM_MATH(ceil)(kf_abs(kf_norm(deg - rank->mrot)) / TANK_TURN_SPEED);
  gm_simShot(g, rank->mx, rank->my, deg, H_SWEEP, GM_TMP_X(g), GM_TMP_Y(g), GM_TMP_B(g), 0, GM_TMP_STRIDE);
  gm_shot_eval eval=gm_evaluateShot(g, GM_TMP_X(g), GM_TMP_Y(g), GM_TMP_B(g), 0, GM_TMP_STRIDE, turnFrames, H_SWEEP, rank->mx, rank->my, deg);
  if (eval.selfBounceEarly || (eval.selfReboundClose && !eval.isPointBlank)) return;

  kf_real q = eval.weightedScore
    + (eval.isCheckmate ? GM_R(0.50) : GM_R(0.0))
    + (eval.isPointBlank ? GM_R(0.35) : GM_R(0.0))
    + (eval.isFastDirect ? GM_R(0.18) : GM_R(0.0))
    + (eval.isFastBank ? GM_R(0.08) : GM_R(0.0));
  kf_real eff = q * gm_turn_decay[turnFrames];
  gm_rankAngle(rank,idx,deg,turnFrames,eff);
}

GM_PHASE gm_sweep gm_sweepAimAngles(gm_state *g) {
  kf_real mx = g->me.x, my = g->me.y;
  kf_real mrot = g->me.rotation;
  gm_sweep_rank rank={mx,my,mrot,mrot,0,-GM_R(1.0),-GM_R(1.0),99,-1,-1};
  for (int i=GM_WORKER; i<36; i+=GM_GROUP) GM_BEAM(g, sweepTested, i)=0;

  GM_SYNC();
  // Pass 1: all 18 even lattice angles (every 20 degrees).
#ifdef GM_WARP
  gm_sweep_rank candidate=rank;
  if (GM_WORKER<18) gm_testAngleIdx(g,2*GM_WORKER,&candidate);
  for(int i=0;i<18;++i) {
    kf_real q=__shfl_sync(0xffffffffu,candidate.topQ1,i);
    if(q>=0) {
      kf_real angle=kf_norm(20*i);
      int turns=GM_MATH(ceil)(kf_abs(kf_norm(angle-mrot))/TANK_TURN_SPEED);
      gm_rankAngle(&rank,2*i,angle,turns,q);
    }
  }
  GM_SYNC();
#else
  for (int a = 0; a < 36; a += 2) {
    gm_testAngleIdx(g, a, &rank);
  }

#endif
  if (GM_WORKER==0) {
    // Pass 2: refine +-10 deg neighbors around top 2 coarse hits + direct angle toward oppHunter.
    if (rank.topA1 >= 0 && rank.topQ1 > GM_R(0.02)) {
      gm_testAngleIdx(g, rank.topA1 - 1, &rank);
      gm_testAngleIdx(g, rank.topA1 + 1, &rank);
    }
    if (rank.topA2 >= 0 && rank.topQ2 > GM_R(0.02)) {
      gm_testAngleIdx(g, rank.topA2 - 1, &rank);
      gm_testAngleIdx(g, rank.topA2 + 1, &rank);
    }
    kf_real dirToOpp = kf_norm(GM_MATH(atan2)(g->opp.y - my, g->opp.x - mx) * RAD2DEG + GM_R(90.0));
    int snapDirect = gm_round(dirToOpp * GM_R(0.1));
    gm_testAngleIdx(g, snapDirect, &rank);

    g->policy->sweepOut.bestAngle = rank.bestAngle;
    g->policy->sweepOut.bestQuality = rank.bestQuality;
    g->policy->sweepOut.bestTurnFrames = rank.bestTurnFrames;
  }
  GM_SYNC();
  return g->policy->sweepOut;
}

/* Stable rank: the serial insertion sort orders equal scores by child index. */
GM_FN void gm_sortChildren(gm_state *g,int nCh) {
#ifdef GM_WARP
  // Bitonic merge on up to four rows of a warp. Every key has a unique
  // original index; padding sorts last even for a negative candidate score.
  int lane=GM_WORKER;
  int width=nCh<=32 ? 32 : nCh<=64 ? 64 : 128;
  int ids[4];
  kf_real scores[4];
#pragma unroll
  for(int row=0;row<4;++row) {
    ids[row]=32*row+lane;
    scores[row]=ids[row]<nCh ? GM_BEAM(g,cScore,ids[row]) : -GM_R(3.4e38);
  }
  for(int span=2;span<=width;span*=2) {
    for(int distance=span/2;distance;distance/=2) {
#pragma unroll
      for(int row=0;row<4;++row) {
        int pos=32*row+lane;
        if(pos>=width) continue;
        bool front=(pos & span)==0;
        if(distance<32) {
          int peer=__shfl_xor_sync(0xffffffffu,ids[row],distance);
          kf_real score=__shfl_xor_sync(0xffffffffu,scores[row],distance);
          bool peerFirst=score>scores[row] || (score==scores[row] && peer<ids[row]);
          if(peerFirst==(front==((pos & distance)==0))) {
            ids[row]=peer;
            scores[row]=score;
          }
        } else if((pos & distance)==0) {
          int mate=row^(distance/32);
          bool peerFirst=scores[mate]>scores[row] || (scores[mate]==scores[row] && ids[mate]<ids[row]);
          if(peerFirst==front) {
            int id=ids[mate]; ids[mate]=ids[row]; ids[row]=id;
            kf_real score=scores[mate]; scores[mate]=scores[row]; scores[row]=score;
          }
        }
      }
    }
  }
#pragma unroll
  for(int row=0;row<4;++row)
    if(32*row+lane<nCh) GM_BEAM(g,sortOrder,32*row+lane)=ids[row];
  GM_SYNC();
#else
  for (int i = 0; i < nCh; i++) GM_BEAM(g, sortOrder, i) = i;
  for (int i = 1; i < nCh; i++) {
    int key = GM_BEAM(g, sortOrder, i);
    kf_real ks = GM_BEAM(g, cScore, key);
    int j = i - 1;
    while (j >= 0 && GM_BEAM(g, cScore, GM_BEAM(g, sortOrder, j)) < ks) {
      GM_BEAM(g, sortOrder, j + 1) = GM_BEAM(g, sortOrder, j);
      j--;
    }
    GM_BEAM(g, sortOrder, j + 1) = key;
  }
#endif
}


enum { GM_COMBAT, GM_EMERGENCY, GM_SETTLEMENT };

/* Preserve first-per-root admission, then the serial diversity check against
 * already admitted children. The warp copies the selected poses in parallel. */
GM_FN int gm_selectChildren(gm_state *g,int nCh,int beamCap,kf_real dupDistSq,int mode) {
  gm_sortChildren(g,nCh);
  int count=0;
  if (GM_WORKER==0) {
    for(int i=0;i<nCh;++i) GM_BEAM(g,selectedFlag,i)=0;
    for(int m=0;m<9;++m) GM_BEAM(g,bestPerM0,m)=-1;
    for(int k=0;k<nCh;++k) {
      int i=GM_BEAM(g,sortOrder,k), root=GM_BEAM(g,cM0,i);
      if(mode!=GM_SETTLEMENT && !GM_BEAM(g,cAlive,i)) continue;
      if(GM_BEAM(g,bestPerM0,root)>=0) continue;
      GM_BEAM(g,bestPerM0,root)=i;
      if(GM_BEAM(g,cAlive,i)) {
        GM_BEAM(g,selectedFlag,i)=1;
        GM_BEAM(g,selectedChild,count++)=i;
      }
    }
    for(int k=0;k<nCh && count<beamCap;++k) {
      int i=GM_BEAM(g,sortOrder,k);
      if(GM_BEAM(g,selectedFlag,i) || !GM_BEAM(g,cAlive,i)) continue;
      int dup=0;
      for(int p=0;p<count;++p) {
        int j=GM_BEAM(g,selectedChild,p);
        if(GM_BEAM(g,cM0,j)!=GM_BEAM(g,cM0,i)) continue;
        kf_real dx=GM_BEAM(g,cX,j)-GM_BEAM(g,cX,i), dy=GM_BEAM(g,cY,j)-GM_BEAM(g,cY,i);
        if(dx*dx+dy*dy<dupDistSq && kf_abs(kf_norm(GM_BEAM(g,cRot,j)-GM_BEAM(g,cRot,i)))<18) {
          dup=1;
          break;
        }
      }
      if(!dup) GM_BEAM(g,selectedChild,count++)=i;
    }
  }
  count=GM_FROM0(count);
  GM_SYNC();
  for(int p=GM_WORKER;p<count;p+=GM_GROUP) {
    int i=GM_BEAM(g,selectedChild,p);
    GM_BEAM(g,pM0,p)=GM_BEAM(g,cM0,i);
    GM_BEAM(g,pPrevM,p)=GM_BEAM(g,cPrevM,i);
    GM_BEAM(g,pX,p)=GM_BEAM(g,cX,i);
    GM_BEAM(g,pY,p)=GM_BEAM(g,cY,i);
    GM_BEAM(g,pRot,p)=GM_BEAM(g,cRot,i);
    GM_BEAM(g,pAlive,p)=1;
    GM_BEAM(g,pDeathT,p)=999;
    GM_BEAM(g,pWallPen,p)=GM_BEAM(g,cWallPen,i);
    GM_BEAM(g,pScore,p)=GM_BEAM(g,cScore,i);
    if(mode==GM_COMBAT) {
      GM_BEAM(g,pRiskPen,p)=GM_BEAM(g,cRiskPen,i);
      GM_BEAM(g,pPhMask,p)=GM_BEAM(g,cPhMask,i);
      GM_BEAM(g,pShotBonus,p)=GM_BEAM(g,cShotBonus,i);
      GM_BEAM(g,pSt1Bonus,p)=GM_BEAM(g,cSt1Bonus,i);
      GM_BEAM(g,pSt2Bonus,p)=GM_BEAM(g,cSt2Bonus,i);
    } else GM_BEAM(g,pMinClear,p)=GM_BEAM(g,cMinClear,i);
  }
  GM_SYNC();
  return count;
}

GM_PHASE int gm_solvePostKill(gm_state *g) {
  if (g->policy->nLiveBullets == 0) return 8;

  int elapsedDead = g->memory->oppDeadFrame >= 0 ? (g->memory->roundFrame - g->memory->oppDeadFrame) : 0;
  int remFrames = gm_min(H_BULLET - 1, gm_max(2, 77 - elapsedDead));

  // Fast path 1: check staying still first (<= 77 steps).
  kf_real stayMinCl = GM_R(8.0);
  int stayAlive = 1;
  for (int t = 1; t <= remFrames; t++) {
    kf_real cl = gm_liveBulletClearanceAt(g, g->me.x, g->me.y, g->me.rotation, t);
    if (cl < GM_R(0.0)) { stayAlive = 0; break; }
    if (cl < stayMinCl) stayMinCl = cl;
  }
  if (stayAlive && stayMinCl >= GM_R(0.45)) return 8;

  // Fast path 2: test all 9 constant moves (<= 693 steps).
  int bestConstM = stayAlive ? 4 : -1;
  kf_real bestConstCl = stayAlive ? stayMinCl : -GM_R(1.0);
  for (int m = GM_WORKER; m < 9; m+=GM_GROUP) {
    if (m == 4) continue;
    kf_real x = g->me.x, y = g->me.y;
    kf_real rot = g->me.rotation;
    kf_real minCl = GM_R(8.0);
    int ok = 1;
    for (int t = 1; t <= remFrames; t++) {
      gm_tankStep(g, x, y, rot, m);
      x = g->outX; y = g->outY; rot = g->outRot;
      kf_real cl = gm_liveBulletClearanceAt(g, x, y, rot, t);
      if (cl < GM_R(0.0)) { ok = 0; break; }
      if (cl < minCl) minCl = cl;
    }
    if (ok && minCl > bestConstCl) {
      bestConstCl = minCl;
      bestConstM = m;
    }
  }
#ifdef GM_WARP
  // Staying wins an equal clearance, then the first constant move wins.
  kf_real localCl=bestConstCl;
  bestConstM=stayAlive ? 4 : -1;
  bestConstCl=stayAlive ? stayMinCl : -1;
  for (int m=0;m<9;++m) {
    kf_real clearance=__shfl_sync(0xffffffffu,localCl,m);
    if(clearance>bestConstCl) { bestConstM=m; bestConstCl=clearance; }
  }
#endif
  if (bestConstM >= 0 && bestConstCl >= GM_R(0.45)) return bestConstM * 2;

  // Fallback: slim multi-epoch survival beam (beamCap = 10).
  int nPar=1;
  if (GM_WORKER==0) {
    GM_BEAM(g, pX, 0) = g->me.x; GM_BEAM(g, pY, 0) = g->me.y; GM_BEAM(g, pRot, 0) = g->me.rotation;
    GM_BEAM(g, pM0, 0) = -1; GM_BEAM(g, pPrevM, 0) = g->memory->lastMove; GM_BEAM(g, pAlive, 0) = 1;
    GM_BEAM(g, pDeathT, 0) = 999; GM_BEAM(g, pMinClear, 0) = GM_R(8.0); GM_BEAM(g, pWallPen, 0) = GM_R(0.0); GM_BEAM(g, pScore, 0) = GM_R(0.0);
  }
  GM_SYNC();
  int curT = 0;
  int beamCap = 10;
  kf_real dupDistSq = (GM_R(0.16) * g->env->scale) * (GM_R(0.16) * g->env->scale);

  for (int ep = 0; ep < 8 && curT < remFrames; ep++) {
    int segLen = gm_min(POST_EPOCHS[ep], remFrames - curT);
    const int * moves = ep <= 1 ? MOVES_ALL : MOVES_DRIVE;
    int nMoves=(moves==MOVES_ALL ? 9 : moves==MOVES_DRIVE ? 7 : 6);
    // Only live children enter the next parent pool.
    int nCh=nPar*nMoves;
    for(int child=GM_WORKER;child<nCh;child+=GM_GROUP) {
        int pi=child/nMoves, mi=child%nMoves;
        int m = moves[mi];
        kf_real x = GM_BEAM(g, pX, pi), y = GM_BEAM(g, pY, pi);
        kf_real rot = GM_BEAM(g, pRot, pi);
        int alive = 1, deathT = 999;
        kf_real minCl = GM_BEAM(g, pMinClear, pi);
        kf_real wPen = GM_BEAM(g, pWallPen, pi);

        for (int f = 1; f <= segLen; f++) {
          int t = curT + f;
          gm_tankStep(g, x, y, rot, m);
          x = g->outX; y = g->outY; rot = g->outRot;
          if (g->outHit) wPen += GM_R(1.0);
          kf_real cl = gm_liveBulletClearanceAt(g, x, y, rot, t);
          if (cl < GM_R(0.0)) {
            alive = 0;
            deathT = t;
            minCl = GM_R(0.0);
            break;
          }
          if (cl < minCl) minCl = cl;
        }

        int rootM = ep == 0 ? m : GM_BEAM(g, pM0, pi);
        kf_real chScore = alive
          ? GM_R(100000.0) + GM_R(300.0) * gm_min(minCl, GM_R(2.5)) - GM_R(6.0) * wPen + (rootM == g->memory->lastMove && rootM != 4 ? GM_R(2.0) : GM_R(0.0))
          : -GM_R(100000.0) + deathT * GM_R(1000.0);

        GM_BEAM(g, cX, child) = x; GM_BEAM(g, cY, child) = y; GM_BEAM(g, cRot, child) = rot;
        GM_BEAM(g, cM0, child) = rootM; GM_BEAM(g, cPrevM, child) = m; GM_BEAM(g, cAlive, child) = alive;
        GM_BEAM(g, cDeathT, child) = deathT; GM_BEAM(g, cMinClear, child) = minCl; GM_BEAM(g, cWallPen, child) = wPen;
        GM_BEAM(g, cScore, child) = chScore;
    }
    GM_SYNC();

    if (nCh == 0) break;
    curT += segLen;

    nPar=gm_selectChildren(g,nCh,beamCap,dupDistSq,GM_SETTLEMENT);
    if (nPar == 0) {
      return GM_BEAM(g, cM0, GM_BEAM(g, sortOrder, 0)) * 2;
    }
  }

  int bestM = bestConstM >= 0 ? bestConstM : 4;
  kf_real bestS = -INF;
  for (int p = 0; p < nPar; p++) {
    if (GM_BEAM(g, pScore, p) > bestS) {
      bestS = GM_BEAM(g, pScore, p);
      bestM = GM_BEAM(g, pM0, p);
    }
  }
  return bestM * 2;
}

/* Five combat stages, followed by three possible tail continuations. */
GM_PHASE int gm_runCombatBeam(gm_state *g, int myBulletsCount,int oppBulletsCount,gm_sweep sweep,kf_real moved8Cells) {
  kf_real startX = g->me.x, startY = g->me.y;
  kf_real startRot = g->me.rotation;
  int myCell = gm_cellOf(g, startX, startY);
  int oppCell = gm_cellOf(g, g->opp.x, g->opp.y);
  kf_real startNavDist = gm_contDist(g, startX, startY, GM_COLUMN(g, navDist), GM_COLUMN(g, navNext));
  kf_real startOppDist = gm_contDist(g, startX, startY, GM_COLUMN(g, oppDist), GM_COLUMN(g, oppNext));
  int outOfAmmo = myBulletsCount >= MAX_BULLETS;
  int oppHasAmmo = oppBulletsCount < MAX_BULLETS;
  int oppDeadEnd = g->env->deadEndDepth[oppCell];
  kf_real invS = g->env->invScale;
  kf_real rMaxSq = g->env->maxTankRSq;
  kf_real muzDangerR = GM_R(0.58) * g->env->scale;
  kf_real muzDangerRSq = muzDangerR * muzDangerR;

  // Fast anti-stalemate escalation (crushes defensive Planner without waiting 3,000 frames).
  kf_real stallBoost = gm_min(GM_R(1.0), gm_max(GM_R(0.0), (g->memory->stallTimer - 55) / GM_R(145.0)));
  kf_real navWeight = GM_R(170.0) + GM_R(60.0) * stallBoost;
  kf_real chaseWeight = GM_R(75.0) + GM_R(165.0) * stallBoost;
  kf_real idealRange = GM_R(1.45) - GM_R(0.55) * stallBoost;
  kf_real visitPenWeight = g->memory->stallTimer > 45
    ? gm_min(GM_R(220.0), (g->memory->stallTimer - 45) * GM_R(0.90)) : GM_R(0.0);

  kf_real startSweepErr = kf_abs(kf_norm(sweep.bestAngle - startRot));
  int useSweepAim = !outOfAmmo && sweep.bestQuality > GM_R(0.22) && sweep.bestTurnFrames <= 6;
  int isIdleStuck = moved8Cells < GM_R(0.22) && !(useSweepAim && sweep.bestTurnFrames <= 2 && sweep.bestQuality >= GM_R(0.28));

  // Compute doorway/corner approach pre-aim point (where opponent will emerge along shortest path).
  int hasApproach = 0;
  kf_real approachX = g->opp.x, approachY = g->opp.y;
  int nextToOpp = GM_AT(g, oppNext, myCell);
  if (nextToOpp >= 0) {
    hasApproach = 1;
    int next2 = GM_AT(g, oppNext, nextToOpp);
    if (next2 >= 0 && gm_hasLOS(g, startX, startY, g->env->cellCx[next2], g->env->cellCy[next2])) {
      approachX = g->env->cellCx[next2];
      approachY = g->env->cellCy[next2];
    } else {
      approachX = g->env->cellCx[nextToOpp];
      approachY = g->env->cellCy[nextToOpp];
    }
  }

  // Compute forward escape heading when out of ammo (turn & sprint at 4.0 px/f instead of slow reverse).
  int hasEscapeDir = 0;
  kf_real escapeDeg = startRot;
  if (outOfAmmo) {
    int bestEscNb = -1;
    kf_real bestEscVal = -INF;
    int lo = g->env->adjOff[myCell], hi = g->env->adjOff[myCell + 1];
    for (int e = lo; e < hi; e++) {
      if (g->env->adjCost[e] > GM_R(1.1)) continue;
      int nb = g->env->adjTo[e];
      kf_real v = GM_AT(g, oppDist, nb) - GM_R(2.5) * g->env->deadEndDepth[nb];
      if (v > bestEscVal) {
        bestEscVal = v;
        bestEscNb = nb;
      }
    }
    if (bestEscNb >= 0) {
      hasEscapeDir = 1;
      escapeDeg = kf_norm(GM_MATH(atan2)(g->env->cellCy[bestEscNb] - startY, g->env->cellCx[bestEscNb] - startX) * RAD2DEG + GM_R(90.0));
    }
  }

  int nPar=1;
  if (GM_WORKER==0) {
    for (int i=0; i<9; ++i) GM_BEAM(g, bestM0Score, i)=-INF;
    for (int i=0; i<9; ++i) GM_BEAM(g, bestM0Alive, i)=0;
    for (int i=0; i<9; ++i) GM_BEAM(g, bestM0DeathT, i)=0;
    for (int i=0; i<9; ++i) GM_BEAM(g, bestM0St1Forfeit, i)=GM_R(0.0);

    // Seed parent pool at t = 0.
    GM_BEAM(g, pX, 0) = startX; GM_BEAM(g, pY, 0) = startY; GM_BEAM(g, pRot, 0) = startRot;
    GM_BEAM(g, pM0, 0) = -1; GM_BEAM(g, pPrevM, 0) = g->memory->lastMove; GM_BEAM(g, pAlive, 0) = 1;
    GM_BEAM(g, pDeathT, 0) = 999; GM_BEAM(g, pWallPen, 0) = GM_R(0.0); GM_BEAM(g, pRiskPen, 0) = GM_R(0.0);
    GM_BEAM(g, pShotBonus, 0) = GM_R(0.0); GM_BEAM(g, pSt1Bonus, 0) = GM_R(0.0); GM_BEAM(g, pSt2Bonus, 0) = GM_R(0.0);
    GM_BEAM(g, pPhMask, 0) = 0; GM_BEAM(g, pScore, 0) = GM_R(0.0);
  }
  GM_SYNC();
  int curT = 0;
  int contBase = 0 * H_OPP;
  int huntBase = 1 * H_OPP;
  kf_real dupDistSq = (GM_R(0.17) * g->env->scale) * (GM_R(0.17) * g->env->scale);

  for (int st = 0; st < 5; st++) {
    int segLen = STAGE_LENS[st];
    int beamCap = STAGE_BEAMS[st];
    const int * moves = st < 3 ? MOVES_ALL : st == 3 ? MOVES_DRIVE : MOVES_LATE;
    int nMoves = (moves == MOVES_ALL ? 9 : moves == MOVES_DRIVE ? 7 : 6);
    // Only live children enter the next parent pool.
    int nCh=nPar*nMoves;
    for(int child=GM_WORKER;child<nCh;child+=GM_GROUP) {
        int pi=child/nMoves, mi=child%nMoves;
        int m = moves[mi];
        kf_real x = GM_BEAM(g, pX, pi), y = GM_BEAM(g, pY, pi);
        kf_real rot = GM_BEAM(g, pRot, pi);
        int alive = 1, deathT = 999;
        kf_real wallPen = GM_BEAM(g, pWallPen, pi);
        kf_real riskPen = GM_BEAM(g, pRiskPen, pi);
        int phMask = GM_BEAM(g, pPhMask, pi);
        int rootM = st == 0 ? m : GM_BEAM(g, pM0, pi);

        if (st >= 1 && m != GM_BEAM(g, pPrevM, pi)) wallPen += GM_R(1.2);

        for (int f = 1; f <= segLen; f++) {
          int t = curT + f;
          gm_tankStep(g, x, y, rot, m);
          x = g->outX; y = g->outY; rot = g->outRot;
          if (g->outHit) wallPen += GM_R(22.0);
          else if (g->outSlide) wallPen += GM_R(3.0);

          // Live bullet collision & wall-clear proximity check.
          if (g->policy->nLiveBullets > 0) {
            kf_real dScale = GM_R(1750.0) * gm_flight_decay[t];
            kf_real rCost = gm_checkLiveBulletsAt(g, x, y, rot, t, g->mySeat, dScale);
            if (rCost < GM_R(0.0)) {
              alive = 0;
              deathT = t;
              break;
            }
            riskPen += rCost;
          }

          // Phantom enemy shot check (immediate + delayed hunter drive-and-snap).
          if (g->policy->nPhantom > 0 && t < H_PHANTOM) {
            for (int k = 0; k < g->policy->nPhantom; k++) {
              int bit = 1 << k;
              if (phMask & bit) continue;
              int pIdx = GM_PATH(k,t,H_PHANTOM,MAX_PHANTOM);
              if (!GM_AT(g, phActive, pIdx)) continue;
              kf_real dx = GM_AT(g, phX, pIdx) - x;
              kf_real dy = GM_AT(g, phY, pIdx) - y;
              if (dx * dx + dy * dy <= rMaxSq && gm_pointInShape(g, x, y, rot, GM_AT(g, phX, pIdx), GM_AT(g, phY, pIdx))) {
                phMask |= bit;
                riskPen += GM_AT(g, phWeight, k) * GM_R(1850.0) * gm_phantom_decay[t];
              }
            }
          }

          // Point-blank approach denial: keep oppHunter's muzzle off our hull on t = 1..11!
          if (oppHasAmmo && t <= 11) {
            kf_real mdx = GM_AT(g, oppHunterMuzX, t) - x;
            kf_real mdy = GM_AT(g, oppHunterMuzY, t) - y;
            kf_real md2 = mdx * mdx + mdy * mdy;
            if (md2 < muzDangerRSq && gm_wallClearShort(g, x, y, GM_AT(g, oppHunterMuzX, t), GM_AT(g, oppHunterMuzY, t))) {
              kf_real hx = GM_RESPONSE(g, oppX, huntBase + t);
              kf_real hy = GM_RESPONSE(g, oppY, huntBase + t);
              kf_real hrot = GM_RESPONSE(g, oppRot, huntBase + t);
              kf_real oppToMe = kf_norm(GM_MATH(atan2)(y - hy, x - hx) * RAD2DEG + GM_R(90.0));
              kf_real oppAimErr = kf_abs(kf_norm(oppToMe - hrot));
              if (oppAimErr < GM_R(48.0)) {
                kf_real mdCells = GM_MATH(sqrt)(md2) * invS;
                kf_real closeFrac = (GM_R(0.58) - mdCells) / GM_R(0.58);
                kf_real aimFac = GM_R(1.0) - oppAimErr / GM_R(50.0);
                riskPen += GM_R(620.0) * closeFrac * aimFac * gm_muzzle_decay[t];
              }
            }
          }
        }

        int tEnd = curT + segLen;
        kf_real score;
        if (!alive) {
          score = -GM_R(100000.0) + deathT * GM_R(900.0);
#ifndef GM_WARP
          if (!GM_BEAM(g, bestM0Alive, rootM) && deathT > GM_BEAM(g, bestM0DeathT, rootM)) {
            GM_BEAM(g, bestM0DeathT, rootM) = deathT;
            GM_BEAM(g, bestM0Score, rootM) = score;
          }
#endif
        } else {
          int cell = gm_cellOf(g, x, y);
          int oT = tEnd < H_OPP ? tEnd : H_OPP - 1;
          kf_real ox = GM_RESPONSE(g, oppX, contBase + oT), oy = GM_RESPONSE(g, oppY, contBase + oT);
          kf_real orot = GM_RESPONSE(g, oppRot, contBase + oT);
          kf_real hx = GM_RESPONSE(g, oppX, huntBase + oT), hy = GM_RESPONSE(g, oppY, huntBase + oT);
          kf_real hrot = GM_RESPONSE(g, oppRot, huntBase + oT);
          kf_real distCont = gm_hypot(ox - x, oy - y) * invS;
          kf_real distHunt = gm_hypot(hx - x, hy - y) * invS;
          kf_real curOppDist = gm_contDist(g, x, y, GM_COLUMN(g, oppDist), GM_COLUMN(g, oppNext));

          score = GM_BEAM(g, pShotBonus, pi) - riskPen - wallPen;

          // Close/mid-range LOS turn-race & exposure evaluation.
          int losHunt = 0;
          int losCont = 0;
          if (distHunt < GM_R(4.5)) losHunt = gm_hasLOS(g, x, y, hx, hy);
          if (distCont < GM_R(4.5)) {
            losCont = gm_hypot(ox - hx, oy - hy) < GM_R(0.14) * g->env->scale ? losHunt : gm_hasLOS(g, x, y, ox, oy);
          }
          int anyLOS = losHunt || losCont;

          if (outOfAmmo) {
            // Evade & reload: break LOS, stay out of dead ends, and turn nose along open escape lane.
            score += GM_R(135.0) * gm_min(GM_R(5.0), curOppDist) - GM_R(320.0) * g->env->deadEndDepth[cell];
            if (anyLOS) {
              kf_real dL = losHunt && (!losCont || distHunt <= distCont) ? distHunt : distCont;
              score -= GM_R(950.0) / (GM_R(0.35) + dL);
            }
            if (hasEscapeDir) {
              kf_real escErr = kf_abs(kf_norm(escapeDeg - rot));
              score += GM_R(65.0) * GM_MATH(cos)(escErr * DEG);
            }
            kf_real disp = gm_hypot(x - startX, y - startY) * invS;
            score += GM_R(35.0) * gm_min(GM_R(2.2), disp);
          } else {
            // Navigation progress toward opponent / top ambush spot.
            kf_real curNavDist = gm_contDist(g, x, y, GM_COLUMN(g, navDist), GM_COLUMN(g, navNext));
            score += navWeight * (startNavDist - curNavDist);

            // Pursuit toward dynamic optimal standoff distance.
            kf_real startIdeal = gm_max(GM_R(0.0), startOppDist - idealRange);
            kf_real curIdeal = gm_max(GM_R(0.0), curOppDist - idealRange);
            score += chaseWeight * (startIdeal - curIdeal);

            // Mild firing-zone & 1-bounce cover bonus (fades with stallBoost to avoid camping).
            if (g->policy->maxShotScore > GM_R(0.0) && GM_AT(g, shotScore, cell) > GM_R(0.0) && stallBoost < GM_R(0.7)) {
              kf_real rel = GM_AT(g, shotScore, cell) / g->policy->maxShotScore;
              kf_real fade = GM_R(1.0) - stallBoost;
              score += GM_R(55.0) * fade * rel;
              if (!GM_AT(g, losCell, cell) && GM_AT(g, bankScore, cell) > GM_R(0.0)) {
                score += GM_R(35.0) * fade * (GM_AT(g, bankScore, cell) / g->policy->maxShotScore);
              }
            }

            // Direct-LOS close-quarters turn-race & approach-denial geometry.
            int closeDirectDuel = 0;
            if (anyLOS) {
              int useH = losHunt && (!losCont || distHunt <= distCont);
              kf_real tx = useH ? hx : ox;
              kf_real ty = useH ? hy : oy;
              kf_real trot = useH ? hrot : orot;
              kf_real dC = useH ? distHunt : distCont;
              if (dC <= GM_R(1.8)) closeDirectDuel = 1;

              kf_real toOpp = kf_norm(GM_MATH(atan2)(ty - y, tx - x) * RAD2DEG + GM_R(90.0));
              kf_real toMe = kf_norm(toOpp + GM_R(180.0));
              kf_real myErr = kf_abs(kf_norm(toOpp - rot));
              kf_real oppErr = kf_abs(kf_norm(toMe - trot));
              kf_real myTurns = gm_max(GM_R(0.0), (myErr - GM_R(7.0)) / GM_R(10.0));
              kf_real oppTurns = gm_max(GM_R(0.0), (oppErr - GM_R(7.0)) / GM_R(10.0));

              // Exposure penalty when opponent can beat or tie us to the draw.
              if (oppHasAmmo && oppErr < GM_R(68.0) && oppTurns <= myTurns + GM_R(0.8)) {
                kf_real danger = (GM_R(540.0) / (GM_R(0.35) + dC)) * GM_MATH(exp)(-oppTurns * GM_R(0.22));
                score -= (oppTurns + GM_R(1.0) < myTurns) ? danger : GM_R(0.45) * danger;
              }

              // Do not drive face-first inside 0.75 cells of an aimed opponent unless our barrel is on.
              if (oppHasAmmo && dC < GM_R(0.75) && oppErr < GM_R(50.0) && myErr > GM_R(18.0)) {
                score -= GM_R(420.0) * (GM_R(0.75) - dC);
              }

              // Active close-quarters turn-race offense: bring barrel onto target fast!
              if (dC <= GM_R(2.4) && myTurns <= oppTurns + GM_R(2.5)) {
                kf_real prox = gm_min(GM_R(1.8), GM_R(1.8) / (GM_R(0.55) + dC));
                score += GM_R(180.0) * prox * GM_MATH(cos)(myErr * DEG);
                if (myErr <= GM_R(14.0) && myTurns + GM_R(0.8) < oppTurns) {
                  score += GM_R(240.0) / (GM_R(0.45) + dC);
                }
              }
            }

            // 3-tier aim guidance: snap-aim -> corner/doorway pre-aim -> tactical cell aim.
            if (useSweepAim && tEnd <= 6 && !closeDirectDuel) {
              kf_real err = kf_abs(kf_norm(sweep.bestAngle - rot));
              score += (startSweepErr - err) * (GM_R(4.8) * sweep.bestQuality);
              if (err <= GM_R(6.0)) score += GM_R(160.0) * sweep.bestQuality;
            } else if (!anyLOS && curOppDist <= GM_R(3.6) && hasApproach) {
              kf_real doorDeg = kf_norm(GM_MATH(atan2)(approachY - y, approachX - x) * RAD2DEG + GM_R(90.0));
              kf_real doorErr = kf_abs(kf_norm(doorDeg - rot));
              score += GM_R(62.0) * GM_MATH(cos)(doorErr * DEG);
            } else if (GM_AT(g, cellHasAim, cell) && g->policy->maxShotScore > GM_R(0.0)) {
              kf_real err = kf_abs(kf_norm(GM_AT(g, cellBestAimDeg, cell) - rot));
              score += GM_R(28.0) * (GM_AT(g, shotScore, cell) / g->policy->maxShotScore) * GM_MATH(cos)(err * DEG);
            }

            // Dead-end avoidance (stronger when opponent is close enough to trap us).
            int de = g->env->deadEndDepth[cell];
            if (de > 0 && !(curOppDist < GM_R(2.0) && oppDeadEnd > de)) {
              kf_real trapMult = curOppDist < GM_R(2.2) ? GM_R(1.8) : GM_R(1.0);
              score -= GM_R(115.0) * trapMult * de;
            }

            // Anti-stall exploration heat.
            if (visitPenWeight > GM_R(0.0)) {
              score -= visitPenWeight * g->memory->visitHeat[cell];
            }

            // Anti-freeze pressure & mobility reward.
            kf_real disp = gm_hypot(x - startX, y - startY) * invS;
            if (isIdleStuck) {
              if (rootM == 4) score -= GM_R(40.0);
              if (disp < GM_R(0.35)) score -= GM_R(75.0) * (GM_R(0.35) - disp);
            } else if (!useSweepAim) {
              score += GM_R(24.0) * gm_min(GM_R(2.2), disp);
            }
          }

          // Gentle action continuity tie-breaker (never reward staying idle!).
          if (rootM == g->memory->lastMove && rootM != 4) score += GM_R(4.5);
        }

        GM_BEAM(g, cX, child) = x; GM_BEAM(g, cY, child) = y; GM_BEAM(g, cRot, child) = rot;
        GM_BEAM(g, cM0, child) = rootM; GM_BEAM(g, cPrevM, child) = m; GM_BEAM(g, cAlive, child) = alive;
        GM_BEAM(g, cDeathT, child) = deathT; GM_BEAM(g, cWallPen, child) = wallPen; GM_BEAM(g, cRiskPen, child) = riskPen;
        GM_BEAM(g, cShotBonus, child) = GM_BEAM(g, pShotBonus, pi); GM_BEAM(g, cSt1Bonus, child) = GM_BEAM(g, pSt1Bonus, pi);
        GM_BEAM(g, cSt2Bonus, child) = GM_BEAM(g, pSt2Bonus, pi); GM_BEAM(g, cPhMask, child) = phMask; GM_BEAM(g, cScore, child) = score;
    }
    GM_SYNC();

    if (nCh == 0) break;
#ifdef GM_WARP
    for(int root=GM_WORKER;root<9;root+=GM_GROUP) {
      if(GM_BEAM(g,bestM0Alive,root)) continue;
      int latest=GM_BEAM(g,bestM0DeathT,root);
      for(int i=0;i<nCh;++i) {
        if(GM_BEAM(g,cM0,i)==root && !GM_BEAM(g,cAlive,i) && GM_BEAM(g,cDeathT,i)>latest) {
          latest=GM_BEAM(g,cDeathT,i);
          GM_BEAM(g,bestM0Score,root)=GM_BEAM(g,cScore,i);
        }
      }
      GM_BEAM(g,bestM0DeathT,root)=latest;
    }
#endif
    curT += segLen;

    // Stable score order within each stage (nCh <= 90).
    nPar=gm_selectChildren(g,nCh,beamCap,dupDistSq,GM_COMBAT);
    if (nPar == 0) break;

    // Exact future heading-shot lookahead at t = 2 (st=1) and t = 5 (st=2):
    // rewards turning + stepping around corners directly into point-blank & lethal bank poses.
    if (!outOfAmmo && (st == 1 || st == 2)) {
      kf_real discount = st == 1 ? GM_R(0.78) : GM_R(0.52);
      int flightLim = 28;
      for (int p = GM_WORKER; p < nPar; p+=GM_GROUP) {
        gm_simShot(g, GM_BEAM(g, pX, p), GM_BEAM(g, pY, p), GM_BEAM(g, pRot, p), flightLim, GM_TMP_X(g), GM_TMP_Y(g), GM_TMP_B(g), 0, GM_TMP_STRIDE);
        gm_shot_eval eval=gm_evaluateShot(g, GM_TMP_X(g), GM_TMP_Y(g), GM_TMP_B(g), 0, GM_TMP_STRIDE, curT - 1, flightLim, GM_BEAM(g, pX, p), GM_BEAM(g, pY, p), GM_BEAM(g, pRot, p));
        if (eval.selfBounceEarly || (eval.selfReboundClose && !eval.isPointBlank)) continue;
        if (eval.weightedScore > GM_R(0.22) || eval.isPointBlank || eval.isCheckmate) {
          kf_real bonus = discount * (
            GM_R(1250.0) * eval.weightedScore
            + (eval.isCheckmate ? GM_R(950.0) : GM_R(0.0))
            + (eval.isPointBlank ? GM_R(550.0) : GM_R(0.0))
            + (eval.isFastDirect ? GM_R(260.0) : GM_R(0.0))
          );
          if (st == 1) {
            if (bonus > GM_BEAM(g, pSt1Bonus, p)) GM_BEAM(g, pSt1Bonus, p) = bonus;
          } else {
            if (bonus > GM_BEAM(g, pSt2Bonus, p)) GM_BEAM(g, pSt2Bonus, p) = bonus;
          }
          kf_real newBest = GM_BEAM(g, pSt1Bonus, p) > GM_BEAM(g, pSt2Bonus, p) ? GM_BEAM(g, pSt1Bonus, p) : GM_BEAM(g, pSt2Bonus, p);
          if (newBest > GM_BEAM(g, pShotBonus, p)) {
            GM_BEAM(g, pScore, p) += newBest - GM_BEAM(g, pShotBonus, p);
            GM_BEAM(g, pShotBonus, p) = newBest;
          }
        }
      }
      GM_SYNC();
    }
  }

  // Collect final scores per root m0, plus 15-frame tail survival verification (frames 22..36).
  int survivingM0Count = 0;
  int tailEnd = gm_min(36, g->policy->liveBulletHoriz - 1);
  for (int p = GM_WORKER; p < nPar; p+=GM_GROUP) {
    kf_real finalScore = GM_BEAM(g, pScore, p);

    if (g->policy->nLiveBullets > 0 && curT < tailEnd) {
      int mPrev = GM_BEAM(g, pPrevM, p);
      int mRev = MOVE_REVERSE_MAP[mPrev];
      int anyTailSurv = 0;
      int bestTailDeath = curT;
      for (int ci = 0; ci < 3; ci++) {
        int cm = ci == 0 ? mPrev : ci == 1 ? 4 : mRev;
        if (ci == 2 && (mRev == mPrev || mRev == 4)) continue;
        if (ci == 1 && mPrev == 4) continue;
        kf_real tx = GM_BEAM(g, pX, p), ty = GM_BEAM(g, pY, p);
        kf_real trot = GM_BEAM(g, pRot, p);
        int ok = 1;
        int dt = tailEnd;
        for (int t = curT + 1; t <= tailEnd; t++) {
          gm_tankStep(g, tx, ty, trot, cm);
          tx = g->outX; ty = g->outY; trot = g->outRot;
          if (gm_checkLiveBulletsAt(g, tx, ty, trot, t, g->mySeat, GM_R(0.0)) < GM_R(0.0)) {
            ok = 0;
            dt = t;
            break;
          }
        }
        if (ok) { anyTailSurv = 1; break; }
        if (dt > bestTailDeath) bestTailDeath = dt;
      }
      if (!anyTailSurv) {
        finalScore -= GM_R(45000.0) - (bestTailDeath - curT) * GM_R(900.0);
      }
    }

    GM_BEAM(g,pScore,p)=finalScore;
  }
  GM_SYNC();
  if (GM_WORKER==0) for(int p=0;p<nPar;++p) {
    int rm=GM_BEAM(g,pM0,p);
    kf_real finalScore=GM_BEAM(g,pScore,p);
    kf_real forfeit = GM_BEAM(g, pSt1Bonus, p) > GM_BEAM(g, pSt2Bonus, p) ? (GM_BEAM(g, pSt1Bonus, p) - GM_BEAM(g, pSt2Bonus, p)) : GM_R(0.0);
    if (!GM_BEAM(g, bestM0Alive, rm)) {
      GM_BEAM(g, bestM0Alive, rm) = 1;
      GM_BEAM(g, bestM0Score, rm) = finalScore;
      GM_BEAM(g, bestM0St1Forfeit, rm) = forfeit;
      survivingM0Count++;
    } else if (finalScore > GM_BEAM(g, bestM0Score, rm)) {
      GM_BEAM(g, bestM0Score, rm) = finalScore;
      GM_BEAM(g, bestM0St1Forfeit, rm) = forfeit;
    }
  }

  GM_SYNC();
  return GM_FROM0(survivingM0Count);
}

GM_PHASE void gm_runEmergencyDodge(gm_state *g) {
  int nPar=1;
  if (GM_WORKER==0) {
    GM_BEAM(g, pX, 0) = g->me.x; GM_BEAM(g, pY, 0) = g->me.y; GM_BEAM(g, pRot, 0) = g->me.rotation;
    GM_BEAM(g, pM0, 0) = -1; GM_BEAM(g, pPrevM, 0) = g->memory->lastMove; GM_BEAM(g, pAlive, 0) = 1;
    GM_BEAM(g, pDeathT, 0) = 999; GM_BEAM(g, pMinClear, 0) = GM_R(8.0); GM_BEAM(g, pWallPen, 0) = GM_R(0.0); GM_BEAM(g, pScore, 0) = GM_R(0.0);

    for (int i=0; i<9; ++i) GM_BEAM(g, emergScore, i)=-INF;
    for (int i=0; i<9; ++i) GM_BEAM(g, emergAlive, i)=0;
    for (int i=0; i<9; ++i) GM_BEAM(g, emergDeathT, i)=0;
  }
  GM_SYNC();
  int curT = 0;
  kf_real dupDistSq = (GM_R(0.14) * g->env->scale) * (GM_R(0.14) * g->env->scale);

  for (int st = 0; st < 6; st++) {
    int segLen = EMERG_LENS[st];
    int beamCap = EMERG_BEAMS[st];
    const int * moves = st < 2 ? MOVES_ALL : st == 5 ? MOVES_LATE : MOVES_DRIVE;
    int nMoves=(moves==MOVES_ALL ? 9 : moves==MOVES_DRIVE ? 7 : 6);
    // Only live children enter the next parent pool.
    int nCh=nPar*nMoves;
    for(int child=GM_WORKER;child<nCh;child+=GM_GROUP) {
        int pi=child/nMoves, mi=child%nMoves;
        int m = moves[mi];
        kf_real x = GM_BEAM(g, pX, pi), y = GM_BEAM(g, pY, pi);
        kf_real rot = GM_BEAM(g, pRot, pi);
        int alive = 1, deathT = 999;
        kf_real minCl = GM_BEAM(g, pMinClear, pi);
        kf_real wPen = GM_BEAM(g, pWallPen, pi);
        int rootM = st == 0 ? m : GM_BEAM(g, pM0, pi);

        for (int f = 1; f <= segLen; f++) {
          int t = curT + f;
          gm_tankStep(g, x, y, rot, m);
          x = g->outX; y = g->outY; rot = g->outRot;
          if (g->outHit) wPen += GM_R(1.0);
          kf_real cl = gm_liveBulletClearanceAt(g, x, y, rot, t);
          if (cl < GM_R(0.0)) {
            alive = 0;
            deathT = t;
            minCl = GM_R(0.0);
            break;
          }
          if (cl < minCl) minCl = cl;
        }

        kf_real score;
        if (!alive) {
          score = -GM_R(100000.0) + deathT * GM_R(1000.0);
#ifndef GM_WARP
          if (!GM_BEAM(g, emergAlive, rootM) && deathT > GM_BEAM(g, emergDeathT, rootM)) {
            GM_BEAM(g, emergDeathT, rootM) = deathT;
            GM_BEAM(g, emergScore, rootM) = score;
          }
#endif
        } else {
          int de = g->env->deadEndDepth[gm_cellOf(g, x, y)];
          score = GM_R(10000.0) + GM_R(400.0) * gm_min(minCl, GM_R(2.2)) - GM_R(45.0) * de - GM_R(5.0) * wPen;
        }

        GM_BEAM(g, cX, child) = x; GM_BEAM(g, cY, child) = y; GM_BEAM(g, cRot, child) = rot;
        GM_BEAM(g, cM0, child) = rootM; GM_BEAM(g, cPrevM, child) = m; GM_BEAM(g, cAlive, child) = alive;
        GM_BEAM(g, cDeathT, child) = deathT; GM_BEAM(g, cMinClear, child) = minCl; GM_BEAM(g, cWallPen, child) = wPen;
        GM_BEAM(g, cScore, child) = score;
    }
    GM_SYNC();

    if (nCh == 0) break;
#ifdef GM_WARP
    for(int root=GM_WORKER;root<9;root+=GM_GROUP) {
      if(GM_BEAM(g,emergAlive,root)) continue;
      int latest=GM_BEAM(g,emergDeathT,root);
      for(int i=0;i<nCh;++i) {
        if(GM_BEAM(g,cM0,i)==root && !GM_BEAM(g,cAlive,i) && GM_BEAM(g,cDeathT,i)>latest) {
          latest=GM_BEAM(g,cDeathT,i);
          GM_BEAM(g,emergScore,root)=GM_BEAM(g,cScore,i);
        }
      }
      GM_BEAM(g,emergDeathT,root)=latest;
    }
#endif
    curT += segLen;

    nPar=gm_selectChildren(g,nCh,beamCap,dupDistSq,GM_EMERGENCY);
    if (nPar == 0) break;
  }

  if (GM_WORKER==0) for (int p = 0; p < nPar; p++) {
    if (!GM_BEAM(g, pAlive, p)) continue;
    int rm = GM_BEAM(g, pM0, p);
    if (!GM_BEAM(g, emergAlive, rm) || GM_BEAM(g, pScore, p) > GM_BEAM(g, emergScore, rm)) {
      GM_BEAM(g, emergAlive, rm) = 1;
      GM_BEAM(g, emergScore, rm) = GM_BEAM(g, pScore, p);
    }
  }
  GM_SYNC();
}

GM_FN int gm_lethalFirstStep(gm_state *g,int m0) {
  return g->policy->nLiveBullets>0 && gm_checkLiveBulletsAt(
      g,GM_AT(g,candPostX,m0),GM_AT(g,candPostY,m0),GM_AT(g,candPostRot,m0),1,g->mySeat,0)<0;
}
GM_FN kf_real gm_escapeClearance(gm_state *g,int m0,int c) {
  kf_real x1 = GM_AT(g, candPostX, m0), y1 = GM_AT(g, candPostY, m0);
  kf_real rot1 = GM_AT(g, candPostRot, m0);

  int horizon = 39;
  kf_real rMaxSq = g->env->maxTankRSq;
  kf_real invS = g->env->invScale;


  kf_real x = x1, y = y1;
  kf_real rot = rot1;
  int ok = 1;
  kf_real minOwn = GM_R(8.0);
  for (int t = 2; t <= horizon; t++) {
    gm_tankStep(g, x, y, rot, c);
    x = g->outX; y = g->outY; rot = g->outRot;
    if (g->policy->nLiveBullets > 0 && gm_checkLiveBulletsAt(g, x, y, rot, t, g->mySeat, GM_R(0.0)) < GM_R(0.0)) {
      ok = 0; break;
    }
    int f = t - 1;
    if (f < H_SHOT && GM_AT(g, candShotBounces, GM_PATH(m0,f,H_SHOT,9)) > 0) {
      kf_real bx = GM_AT(g, candShotX, GM_PATH(m0,f,H_SHOT,9)), by = GM_AT(g, candShotY, GM_PATH(m0,f,H_SHOT,9));
      kf_real dx = bx - x, dy = by - y;
      kf_real d2 = dx * dx + dy * dy;
      if (d2 <= rMaxSq && gm_pointInShape(g, x, y, rot, bx, by)) {
        ok = 0; break;
      }
      if (t <= 36) {
        kf_real dCells = GM_MATH(sqrt)(d2) * invS;
        if (dCells < minOwn && (dCells >= GM_R(0.72) || gm_wallClearShort(g, x, y, bx, by))) {
          minOwn = dCells;
        }
      }
    }
  }

  return ok ? minOwn : -1;
}
#ifndef GM_WARP
GM_FN gm_safety gm_verifyFireSafety(gm_state *g,int m0) {
  gm_safety result={0,0};
  if(gm_lethalFirstStep(g,m0)) return result;
  for(int c=0;c<9;++c) {
    kf_real clearance=gm_escapeClearance(g,m0,c);
    if(clearance>=0) {
      ++result.safeCount;
      result.bestOwnClear=gm_max(result.bestOwnClear,clearance);
    }
  }
  return result;
}
#endif

GM_FN int gm_count(gm_state *g,int seat) {
    int n=0;
    for(int i=0;i<g->count;++i) n+=g->bullets[i].owner==seat;
    return n;
}
GM_FN kf_real gm_moved(gm_state *g) {
    gm_memory *m=g->memory;
    if(m->posHistCount<8) return 1;
    int idx=(m->posHistCount-8)%12;
    return gm_hypot(g->me.x-m->posHistX[idx],g->me.y-m->posHistY[idx])*g->env->invScale;
}

GM_FN int gm_act(gm_state *g) {
  // Post-kill settlement: survive all residual bullets (full 78f horizon) without firing.
  if (!g->opp.alive) {
    gm_precomputeBullets(g, H_BULLET);
    int action = gm_solvePostKill(g);

    if (GM_WORKER==0) g->memory->lastMove = action >> 1;
    return action;
  }

  gm_precomputeBullets(g, H_BULLET_COMBAT);

  int myBulletsCount = gm_count(g, g->mySeat);
  int oppBulletsCount = gm_count(g, g->oppSeat);
  int canFire = g->memory->myTriggerReleased && myBulletsCount < MAX_BULLETS;

  // Stall timer: only cools down on real close-range LOS contact (prevents Planner wall-camping stalls).
  kf_real distNowCells = gm_hypot(g->opp.x - g->me.x, g->opp.y - g->me.y) * g->env->invScale;
  if (GM_WORKER==0) {
    int hasLOSNow = distNowCells < GM_R(4.5) && gm_hasLOS(g, g->me.x, g->me.y, g->opp.x, g->opp.y);
    if (distNowCells < GM_R(1.55) && hasLOSNow) {
      g->memory->stallTimer = gm_max(0, g->memory->stallTimer - 3);
    } else {
      g->memory->stallTimer++;
    }
  }
  GM_SYNC();
  kf_real moved8Cells = gm_moved(g);

  gm_precomputeOppResponses(g, distNowCells);
  if (GM_WORKER==0) gm_precomputePhantomShots(g, oppBulletsCount, distNowCells);
  GM_SYNC();
  for(int p=GM_WORKER;p<g->policy->nPhantom;p+=GM_GROUP) gm_tracePhantom(g,p);
  GM_SYNC();
  gm_buildTacticalField(g);

  // 1. Evaluate all 9 candidate frame-0 shots with strict ammo conservation & self-rebound filtering.
  for (int i=GM_WORKER; i<9; i+=GM_GROUP) GM_BEAM(g, shotOffense, i)=-INF;
  for (int i=GM_WORKER; i<9; i+=GM_GROUP) GM_BEAM(g, shotHighVal, i)=0;
  for (int i=GM_WORKER; i<9; i+=GM_GROUP) GM_BEAM(g, shotCovArr, i)=GM_R(0.0);

  int remSlots = MAX_BULLETS - myBulletsCount;
  int cluttered = (g->env->N <= 32 && g->policy->nLiveBullets >= 5) || g->policy->nLiveBullets >= 7;
  kf_real baseThresh = remSlots >= 5 ? GM_R(0.20)
    : remSlots == 4 ? GM_R(0.28)
    : remSlots == 3 ? GM_R(0.38)
    : GM_R(0.99); // remSlots <= 2 strictly reserved for point-blank / fast-direct / checkmate
  kf_real ammoCost = (remSlots >= 5 ? GM_R(140.0)
    : remSlots == 4 ? GM_R(260.0)
    : remSlots == 3 ? GM_R(420.0)
    : remSlots == 2 ? GM_R(520.0)
    : GM_R(620.0)) + (cluttered ? GM_R(200.0) : GM_R(0.0));
  kf_real cadenceExtra = g->memory->framesSinceMyFire <= 4 ? GM_R(0.18)
    : g->memory->framesSinceMyFire <= 8 ? GM_R(0.10) : GM_R(0.0);
  kf_real stallRelax = (g->memory->stallTimer > 150 && remSlots >= 4 && !cluttered) ? GM_R(0.05) : GM_R(0.0);
  kf_real fireThresh = baseThresh + (cluttered ? GM_R(0.16) : GM_R(0.0)) + cadenceExtra - stallRelax;

  if (canFire) {
    for (int m0 = GM_WORKER; m0 < 9; m0+=GM_GROUP) {
      gm_tankStep(g, g->me.x, g->me.y, g->me.rotation, m0);
      GM_AT(g, candPostX, m0) = g->outX;
      GM_AT(g, candPostY, m0) = g->outY;
      GM_AT(g, candPostRot, m0) = g->outRot;
      gm_simShot(g, g->outX, g->outY, g->outRot, H_SHOT, GM_COLUMN(g, candShotX), GM_COLUMN(g, candShotY), GM_COLUMN(g, candShotBounces), GM_SHOT_OFFSET(m0), GM_CAND_STRIDE);
      gm_shot_eval eval=gm_evaluateShot(g, GM_COLUMN(g, candShotX), GM_COLUMN(g, candShotY), GM_COLUMN(g, candShotBounces), GM_SHOT_OFFSET(m0), GM_CAND_STRIDE, 0, H_SHOT, g->outX, g->outY, g->outRot);

      if (eval.selfBounceEarly) continue;
      int isHighVal = eval.isPointBlank || eval.isCheckmate;
      if (eval.selfReboundClose && !isHighVal) continue;

      int passes = 0;
      if (isHighVal) {
        passes = 1;
      } else if (remSlots == 2) {
        passes = eval.isFastDirect && eval.minHitT <= 15 && eval.cov >= GM_R(0.50);
      } else if (remSlots >= 3) {
        int okBounces = eval.hitBounces == 0
          || (eval.hitBounces == 1 && (eval.minHitT <= 30 || (remSlots == 5 && !cluttered && eval.minHitT <= 36 && eval.cov >= GM_R(0.55))))
          || (eval.hitBounces >= 2 && remSlots >= 4 && !cluttered && eval.minHitT <= 26 && eval.cov >= GM_R(0.58));
        if (okBounces) {
          int cadenceOk = g->memory->framesSinceMyFire > 4 || eval.cov >= GM_R(0.55);
          passes = eval.isFastDirect
            || (eval.isFastBank && !cluttered && cadenceOk)
            || (eval.weightedScore >= fireThresh && eval.minHitT <= 36 && eval.cov >= GM_R(0.30));
        }
      }

      if (passes) {
        kf_real val = GM_R(2800.0) * eval.weightedScore
          + (eval.isCheckmate ? GM_R(3200.0) : GM_R(0.0))
          + (eval.isPointBlank ? GM_R(1400.0) : GM_R(0.0))
          + (eval.isFastDirect ? GM_R(750.0) : GM_R(0.0))
          + (eval.isFastBank ? GM_R(300.0) : GM_R(0.0))
          + (eval.cov >= GM_R(0.55) ? GM_R(650.0) * (eval.cov - GM_R(0.55)) : GM_R(0.0))
          - ammoCost;
        if (val > GM_R(0.0)) {
          GM_BEAM(g, shotOffense, m0) = val;
          GM_BEAM(g, shotCovArr, m0) = eval.cov;
          if (isHighVal) GM_BEAM(g, shotHighVal, m0) = 1;
        }
      }
    }
  }

  GM_SYNC();
  // 2. Fast 2-pass aim sweep (<= 23 angles x 34 frames) when armed.
  gm_sweep sweep;
  if (myBulletsCount < MAX_BULLETS) {
    sweep = gm_sweepAimAngles(g);
  } else {
    sweep.bestAngle=g->me.rotation;
    sweep.bestQuality=0;
    sweep.bestTurnFrames=99;
  }

  // 3. Run 5-stage combat beam search (no-fire moves).
  int survivingM0Count = gm_runCombatBeam(g, myBulletsCount, oppBulletsCount, sweep, moved8Cells);
  int anyAlive = survivingM0Count > 0;

  // 4. Emergency pure-survival dodge ONLY if ALL 9 moves died in the main beam.
  if (survivingM0Count == 0 && g->policy->nLiveBullets > 0) {
    gm_runEmergencyDodge(g);
    if (GM_WORKER==0) {
      for (int m0 = 0; m0 < 9; m0++) {
        if (GM_BEAM(g, emergAlive, m0) && !GM_BEAM(g, bestM0Alive, m0)) {
          GM_BEAM(g, bestM0Alive, m0) = 1;
          GM_BEAM(g, bestM0Score, m0) = GM_BEAM(g, emergScore, m0);
          GM_BEAM(g, bestM0St1Forfeit, m0) = GM_R(0.0);
          anyAlive = 1;
        } else if (!anyAlive && GM_BEAM(g, emergScore, m0) > GM_BEAM(g, bestM0Score, m0)) {
          GM_BEAM(g, bestM0Score, m0) = GM_BEAM(g, emergScore, m0);
          GM_BEAM(g, bestM0St1Forfeit, m0) = GM_R(0.0);
        }
      }
    }

  }
  anyAlive=GM_FROM0(anyAlive);
  GM_SYNC();
  // 5. Select best action among 9 no-fire + up to top 3 verified fire candidates.
  int bestAction = 8;
  kf_real bestTotalScore = -INF, bestJitter = 0;

  for (int m0 = 0; m0 < 9; m0++) {
    kf_real score = GM_BEAM(g, bestM0Score, m0);
    kf_real jitter = (gm_rng(g) - GM_R(0.5)) * GM_R(1e-4);
    if (gm_beats(score, jitter, bestTotalScore, bestJitter)) {
      bestTotalScore = score;
      bestJitter = jitter;
      bestAction = m0 * 2;
    }
  }

  if (canFire) {
    int nFire = 0;
    if (GM_WORKER==0) {
      for (int m0 = 0; m0 < 9; m0++) {
        if (GM_BEAM(g, shotOffense, m0) > GM_R(0.0)) GM_BEAM(g, fireOrder, nFire++) = m0;
      }
      // Insertion sort candidate fire moves descending by expected total value.
      for (int i = 1; i < nFire; i++) {
        int key = GM_BEAM(g, fireOrder, i);
        kf_real kv = GM_BEAM(g, bestM0Score, key) - GM_BEAM(g, bestM0St1Forfeit, key) + GM_BEAM(g, shotOffense, key);
        int j = i - 1;
        while (j >= 0) {
          int prev = GM_BEAM(g, fireOrder, j);
          kf_real pv = GM_BEAM(g, bestM0Score, prev) - GM_BEAM(g, bestM0St1Forfeit, prev) + GM_BEAM(g, shotOffense, prev);
          if (pv >= kv) break;
          GM_BEAM(g, fireOrder, j + 1) = prev;
          j--;
        }
        GM_BEAM(g, fireOrder, j + 1) = key;
      }
    }
    nFire=GM_FROM0(nFire);
    GM_SYNC();
    int checkCount = nFire < 3 ? nFire : 3;
#ifdef GM_WARP
    // Lanes [9*i,9*i+9) verify the nine escape moves of firing candidate i.
    int group=GM_WORKER/9;
    kf_real clearance=-1;
    if(group<checkCount) {
      int m=GM_BEAM(g,fireOrder,group);
      if(!gm_lethalFirstStep(g,m)) clearance=gm_escapeClearance(g,m,GM_WORKER%9);
    }
    unsigned int safe=__ballot_sync(0xffffffffu,clearance>=0);
#endif
    for (int i = 0; i < checkCount; i++) {
      int m0 = GM_BEAM(g, fireOrder, i);
      int isHighVal = GM_BEAM(g, shotHighVal, m0) == 1;
#ifdef GM_WARP
      gm_safety safety={__popc((safe>>(9*i))&511u),0};
      for(int c=0;c<9;++c) {
        kf_real d=__shfl_sync(0xffffffffu,clearance,9*i+c);
        safety.bestOwnClear=gm_max(safety.bestOwnClear,d);
      }
#else
      gm_safety safety=gm_verifyFireSafety(g,m0);
#endif

      if (safety.safeCount == 0) {
        if (anyAlive) continue;
        // 100% doomed anyway: allow parting shot to force a double KO.
        kf_real tradeScore = GM_BEAM(g, bestM0Score, m0) + GM_BEAM(g, shotOffense, m0);
        if (gm_beats(tradeScore, 0, bestTotalScore, bestJitter)) {
          bestJitter = 0;
          bestTotalScore = tradeScore;
          bestAction = m0 * 2 + 1;
        }
        continue;
      }

      // Non-critical shots must keep >= 3 surviving escape continuations (blocks self-pincers).
      if (!isHighVal && safety.safeCount < 3) continue;

      kf_real selfPen = GM_R(0.0);
      if (safety.safeCount == 1) selfPen += GM_R(340.0);
      else if (safety.safeCount == 2) selfPen += GM_R(120.0);
      else if (safety.safeCount == 3) selfPen += GM_R(35.0);
      if (safety.bestOwnClear < GM_R(0.55)) {
        kf_real d = GM_R(0.55) - safety.bestOwnClear;
        selfPen += d * d * GM_R(1800.0);
      }

      kf_real totalFireScore = (GM_BEAM(g, bestM0Score, m0) - GM_BEAM(g, bestM0St1Forfeit, m0)) + GM_BEAM(g, shotOffense, m0) - selfPen;
      if (gm_beats(totalFireScore, 0, bestTotalScore, bestJitter)) {
        bestJitter = 0;
        bestTotalScore = totalFireScore;
        bestAction = m0 * 2 + 1;
      }
    }
  }

  if (GM_WORKER==0 && (bestAction & 1) == 1 && GM_BEAM(g, shotCovArr, bestAction >> 1) >= GM_R(0.40)) {
    g->memory->stallTimer = gm_max(0, g->memory->stallTimer - 60);
  }

  int clamped = bestAction >= 0 && bestAction < 18 ? bestAction : 8;

  if (GM_WORKER==0) g->memory->lastMove = clamped >> 1;
  return clamped;
}

/* The JS oracle optionally supplies its five inferred tracker fields after its
 * update. Position history, visit heat, stall bookkeeping and tactical caches
 * always advance through the ordinary decision path. */
GM_FN int kf_heur_gemini_act(gm_state *g,const int *tracked) {
    gm_memory *m=g->memory;
    int fresh=GM_FROM0((int)(m->pending || !m->initialized));
    if(fresh) gm_init(g);
    if (GM_WORKER==0) {
      if(fresh) {
          m->initialized=1; m->pending=0;
          m->lastMove=m->oppLastMove=4;
          m->roundFrame=m->oppMoveStreak=m->posHistCount=m->stallTimer=m->prevOppAlive=0;
          m->framesSinceMyFire=999; m->oppDeadFrame=-1;
          for(int c=0;c<MAX_CELLS;++c) m->visitHeat[c]=0;
          g->policy->cachedOppCell=-1; g->policy->cachedRayFrame=-999;
          g->policy->cachedRayOppX=g->policy->cachedRayOppY=-GM_R(1e9);
          g->policy->cachedStallMode=-1;
      }
      ++m->roundFrame;
      ++m->framesSinceMyFire;
      int h=m->posHistCount++%12;
      m->posHistX[h]=g->me.x; m->posHistY[h]=g->me.y;
      for(int c=0;c<g->env->N;++c) m->visitHeat[c]*=GM_R(0.985);
      int cell=gm_cellOf(g,g->me.x,g->me.y);
      m->visitHeat[cell]=gm_min(8,m->visitHeat[cell]+GM_R(0.16));
      if(!g->opp.alive && m->oppDeadFrame<0) m->oppDeadFrame=m->roundFrame;
      if(m->prevOppAlive) {
          int move=g->previousOppMove;
          m->oppMoveStreak=move==m->oppLastMove ? m->oppMoveStreak+1 : 1;
          m->oppLastMove=move;
      }
      m->prevOppAlive=g->opp.alive;
      m->myTriggerReleased=g->triggerReleased;
      m->oppFiredLastFrame=0;
      for(int i=0;i<g->count;++i) {
          if(g->bullets[i].life!=KF_LIFE) continue;
          if(g->bullets[i].owner==g->oppSeat) m->oppFiredLastFrame=1;
          else m->framesSinceMyFire=0;
      }
      if(tracked) {
          m->oppLastMove=tracked[0]; m->oppMoveStreak=tracked[1];
          m->myTriggerReleased=tracked[2]; m->oppFiredLastFrame=tracked[3];
          m->framesSinceMyFire=tracked[4];
      }
#ifdef GM_COUNT_WORK
      g->policy->tankSteps=g->policy->bulletSteps=0;
#endif
    }
    GM_SYNC();
    return gm_act(g);
}
#endif
