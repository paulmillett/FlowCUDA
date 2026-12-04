
# ifndef SCSP_3D_PSM_BUBBLE_SLIT_H
# define SCSP_3D_PSM_BUBBLE_SLIT_H

# include "../Base/FlowBase.cuh"
# include "../D3Q19/scsp_psm/class_scsp_psm_D3Q19.cuh"
# include <cuda.h>
# include <string>

class scsp_3D_psm_bubble_slit : public FlowBase {
	
private:

	// scalars: 
	int Q;
	int nVoxels;	
	int nBlocks;
	int nThreads;
	int Nx,Ny,Nz;
	int numIolets;
	int nSpheres;
	int nSteps;
	int iskip,jskip,kskip;
	int precision;
	int nVTKOutputs;
	float tau;
	float nu;
	float shearVel;
	float rhoL;
	float rhoV;
	float umax;
	float bodyForx;
	float Q0;
	
	// objects:
	class_scsp_psm_D3Q19 lbm;
		
public:

	scsp_3D_psm_bubble_slit();
	~scsp_3D_psm_bubble_slit();
	void initSystem();
	void cycleForward(int,int);
	void writeOutput(std::string,int);
	
};

# endif  // SCSP_3D_PSM_BUBBLE_SLIT_H