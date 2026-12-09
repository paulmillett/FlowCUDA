
# include "scsp_3D_psm_bubble_slit.cuh"
# include "../IO/GetPot"
# include <string>
# include <math.h>
using namespace std;  



// --------------------------------------------------------
// Constructor:
// --------------------------------------------------------

scsp_3D_psm_bubble_slit::scsp_3D_psm_bubble_slit() : lbm()
{		
	
	// ----------------------------------------------
	// 'GetPot' object containing input parameters:
	// ----------------------------------------------
	
	GetPot inputParams("input.dat");
	
	// ----------------------------------------------
	// lattice parameters:
	// ----------------------------------------------
	
	nVoxels = inputParams("Lattice/nVoxels",0);
	Q = inputParams("Lattice/Q",19);
	Nx = inputParams("Lattice/Nx",1);
	Ny = inputParams("Lattice/Ny",1);
	Nz = inputParams("Lattice/Nz",1);
	
	// ----------------------------------------------
	// GPU parameters:
	// ----------------------------------------------
	
	nThreads = inputParams("GPU/nThreads",512);
	nBlocks = (nVoxels+(nThreads-1))/nThreads;  // integer division
	
	// ----------------------------------------------
	// time parameters:
	// ----------------------------------------------
	
	nSteps = inputParams("Time/nSteps",0);
	
	// ----------------------------------------------
	// Lattice Boltzmann parameters:
	// ----------------------------------------------
	
	nu = inputParams("LBM/nu",0.1666666);
	float Re = inputParams("LBM/Re",2.0);
	umax = inputParams("LBM/umax",0.03);
	rhoL = inputParams("LBM/rhoL",1.05);
	rhoV = inputParams("LBM/rhoV",0.05);
	
	// ----------------------------------------------
	// Sphere parameters:
	// ----------------------------------------------
	
	nSpheres = inputParams("Particles/nSpheres",1);
		
	// ----------------------------------------------
	// iolets parameters:
	// ----------------------------------------------
	
	numIolets = inputParams("Lattice/numIolets",2);
	
	// ----------------------------------------------
	// output parameters:
	// ----------------------------------------------
	
	iskip = inputParams("Output/iskip",1);
	jskip = inputParams("Output/jskip",1);
	kskip = inputParams("Output/kskip",1);
	nVTKOutputs = inputParams("Output/nVTKOutputs",0);
	precision = inputParams("Output/precision",3);
		
	// ----------------------------------------------
	// allocate array memory (host & device):
	// ----------------------------------------------
	
	lbm.allocate();
	lbm.allocate_forces();
	
	// ----------------------------------------------
	// calculate body-force depending on Re:
	// ----------------------------------------------
	
	// calculate umax and required body force:
	float h = float(Nz)/2.0;
	float w = float(Ny)/2.0;
	float rho = rhoL;
	umax = Re*nu/h;      //Re*nu/h;
	// modify if umax is too high due to high Re:
	if (umax > 0.03) {
		umax = 0.03;
		nu = umax*h/Re;
		lbm.setNu(nu);
		cout << "  " << endl;
		cout << "nu = " << nu << endl;	
	}
	bodyForx = 2.0*rho*umax*umax/(Re*h);
	if (Re == 0.0f) bodyForx = 0.0f;
	Q0 = 2.0*bodyForx*h*h*h*(2.0*w)/3.0/nu;
		
	cout << "  " << endl;
	cout << "Re = " << Re << endl;
	cout << "Body Force X-dir = " << bodyForx << endl;
	cout << "nu = " << nu << endl;
	cout << "umax = " << umax << endl;
	cout << "Q0 = " << Q0 << endl; 
	cout << "  " << endl;	
	
	cout << "Done with Constructor!" << endl;
	
}



// --------------------------------------------------------
// Destructor:
// --------------------------------------------------------

scsp_3D_psm_bubble_slit::~scsp_3D_psm_bubble_slit()
{
	lbm.deallocate();
}



// --------------------------------------------------------
// Initialize system:
// --------------------------------------------------------

void scsp_3D_psm_bubble_slit::initSystem()
{		
		
	// ----------------------------------------------
	// 'GetPot' object containing input parameters:
	// ----------------------------------------------
	
	GetPot inputParams("input.dat");
	string latticeSource = inputParams("Lattice/source","box");	
	
	// ----------------------------------------------
	// create the lattice assuming shear flow.
	// ----------------------------------------------	
	
	lbm.create_lattice_box_slit();
	
	// ----------------------------------------------		
	// build the streamIndex[] array.  
	// ----------------------------------------------
		
	lbm.stream_index_pull();
			
	// ----------------------------------------------			
	// initialize macros: 
	// ----------------------------------------------
		
	for (int i=0; i<nVoxels; i++) {
		lbm.setU(i,0.0);
		lbm.setV(i,0.0);
		lbm.setW(i,0.0);
		lbm.setR(i,rhoL);		
	}
	
	// ----------------------------------------------			
	// initialize bubble: 
	// ----------------------------------------------
		
	for (int k=0; k<Nz; k++) {
		for (int j=0; j<Ny; j++) {
			for (int i=0; i<Nx; i++) {		
				int ndx = k*Nx*Ny + j*Nx + i;
				float dx = float(i) - 25.0;
				float dy = float(j) - 31.5;
				float dz = float(k) - 15.0;
				float dr = sqrt(dx*dx + dy*dy + dz*dz);
				if (dr < 8.0) lbm.setR(ndx,rhoV);
				if (dr >= 8.0 && dr < 10.0) {
					float rinter = rhoV + (rhoL-rhoV)/(2.0)*(dr-8.0);
					lbm.setR(ndx,rinter);
				}
			}
		}
	}
		
	// ----------------------------------------------			
	// set periodic boundary conditions: 
	// ----------------------------------------------
	
	lbm.set_pbcFlag(1,1,0);
	
	// ----------------------------------------------
	// set the random number seed: 
	// ----------------------------------------------
	
	srand(time(NULL));
	
	// ----------------------------------------------			
	// initialize spheres: 
	// ----------------------------------------------
		
	float prad = inputParams("Particles/radius",3.0f);	
			
	lbm.set_all_sphere_radii_gaussian(prad,1.0);
	lbm.zero_all_sphere_forces_velocities();
	lbm.randomize_spheres(prad+2.0);
	//lbm.randomize_spheres_no_overlap(1.5,prad+2.0);
		
	// ----------------------------------------------			
	// calculate particle volume fraction: 
	// ----------------------------------------------
	
	float Vbox = float(Nx)*float(Ny)*float(Nz);
	float Vpar = lbm.getTotalParticleVolume();
	float phi = Vpar/Vbox;
	
	cout << "total particle volume fraction = " << phi << endl;
	
	// ----------------------------------------------
	// build the binMap array for neighbor lists: 
	// ----------------------------------------------
	
	lbm.build_cellMap_radix(nBlocks,nThreads);	
	
	// ----------------------------------------------		
	// copy arrays from host to device: 
	// ----------------------------------------------
	
	lbm.memcopy_host_to_device();	
	
	// ----------------------------------------------		
	// relax particles to eliminate any overlapping: 
	// ----------------------------------------------
	
	int nStepRelax = 10000;	
	for (int i=0; i<nStepRelax; i++) lbm.stepPSM_verlet_relax_particles(nBlocks,nThreads);
	
	// ----------------------------------------------		
	// copy arrays from device to host: 
	// ----------------------------------------------
	
	lbm.memcopy_device_to_host();
	
	// ----------------------------------------------		
	// adjust fluid density inside spheres: 
	// ----------------------------------------------
		
	lbm.adjust_fluid_density_inside_spheres();
	
	// ----------------------------------------------		
	// copy arrays from host to device: 
	// ----------------------------------------------
	
	lbm.memcopy_host_to_device();	
	
	// ----------------------------------------------
	// write initial output file:
	// ----------------------------------------------
	
	writeOutput("macros",0);	
	
	// ----------------------------------------------
	// initialize equilibrium populations: 
	// ----------------------------------------------
	
	lbm.initial_equilibrium(nBlocks,nThreads);	
	
	cout << "Done with initialization!" << endl;
	
}



// --------------------------------------------------------
// Cycle forward
// (this function iterates the system by a certain 
//  number of time steps between print-outs):
// --------------------------------------------------------

void scsp_3D_psm_bubble_slit::cycleForward(int stepsPerCycle, int currentCycle)
{
		
	// ----------------------------------------------
	// determine the cummulative number of steps at the
	// beginning of this cycle:
	// ----------------------------------------------
	
	int cummulativeSteps = stepsPerCycle*currentCycle;	
	
	// ----------------------------------------------
	// loop through this cycle:
	// ----------------------------------------------
	
	for (int step=0; step<stepsPerCycle; step++) {
		cummulativeSteps++;	
		lbm.stepPSM_verlet_scmp_slit(bodyForx,nBlocks,nThreads);				
		cudaDeviceSynchronize();
	}
	
	cout << cummulativeSteps << endl;	
		
	// ----------------------------------------------
	// copy arrays from device to host:
	// ----------------------------------------------
	
	lbm.memcopy_device_to_host();
	
	// ----------------------------------------------
	// write output from this cycle:
	// ----------------------------------------------
	
	writeOutput("macros",cummulativeSteps);
		
}



// --------------------------------------------------------
// Write output to file
// --------------------------------------------------------

void scsp_3D_psm_bubble_slit::writeOutput(std::string tagname, int step)
{	
	// ----------------------------------------------
	// decide which VTK file format to use for output
	// ----------------------------------------------
	
	int precision = 3;
	lbm.vtk_structured_output_ruvw(tagname,step,iskip,jskip,kskip,precision);
	lbm.vtk_output_spheres("spheres",step);
	lbm.write_xy_plane_volume_fraction("phi_vs_z",step,5);
}









