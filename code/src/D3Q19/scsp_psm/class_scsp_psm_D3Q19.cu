# include "class_scsp_psm_D3Q19.cuh"
# include "../../IO/GetPot"
# include <math.h>
# include <iostream>
# include <iomanip>
# include <fstream>
# include <string>
# include <sstream>
# include <stdlib.h>
# include <random>
# include <thrust/device_ptr.h>
# include <thrust/sort.h>
# include <thrust/gather.h>
using namespace std;  









// **********************************************************************************************
// Constructor, destructor, and array allocations...
// **********************************************************************************************










// --------------------------------------------------------
// Constructor:
// --------------------------------------------------------

class_scsp_psm_D3Q19::class_scsp_psm_D3Q19()
{
	// LBM attributes:
	Q = 19;
	GetPot inputParams("input.dat");
	Nx = inputParams("Lattice/Nx",1);
	Ny = inputParams("Lattice/Ny",1);
	Nz = inputParams("Lattice/Nz",1);
	Box.x = float(Nx);   // assume dx=1
	Box.y = float(Ny);
	Box.z = float(Nz);
	pbcFlag = make_int3(1,1,1);
	nVoxels = inputParams("Lattice/nVoxels",0);
	nu = inputParams("LBM/nu",0.1666666);
	dt = inputParams("Time/dt",1.0);
	G = inputParams("LBM/G",0.0);
	rhoL = inputParams("LBM/rhoL",1.00);
	rhoV = inputParams("LBM/rhoV",0.05);
	rhoSphere = inputParams("LBM/rhoSphere",0.5);
	forceFlag = false;
	
	// particle data:
	nSpheres = inputParams("Particles/nSpheres",0);
	dem.kN = inputParams("Particles/kN",0.0);
	dem.kT = inputParams("Particles/kT",0.0);
	dem.cN = inputParams("Particles/cN",0.0);
	dem.cT = inputParams("Particles/cT",0.0);
	dem.muFric = inputParams("Particles/muFric",0.0);
	dem.lubforceMax = inputParams("Particles/lubforceMax",0.0);	
	
	// if we need bins, do some calculations:
	binsFlag = false;
	if (nSpheres > 1) binsFlag = true;
	if (binsFlag) {		
		// radix-sort data
		radix.sizeCells = inputParams("Particles/sizeBins",2.0);
		radix.cellMax = inputParams("Particles/binMax",1);
		radix.maxContactNbrs = inputParams("Particles/maxContactNbrs",10);
		radix.numCells.x = int(floor(Nx/radix.sizeCells));
	    radix.numCells.y = int(floor(Ny/radix.sizeCells));
	    radix.numCells.z = int(floor(Nz/radix.sizeCells));
		radix.nCells = radix.numCells.x*radix.numCells.y*radix.numCells.z;
		radix.nncells = 26;		
	}	
	
}



// --------------------------------------------------------
// Destructor:
// --------------------------------------------------------

class_scsp_psm_D3Q19::~class_scsp_psm_D3Q19()
{
		
}



// --------------------------------------------------------
// Allocate arrays:
// --------------------------------------------------------

void class_scsp_psm_D3Q19::allocate()
{
	// allocate array memory (host):
    uH = (float*)malloc(nVoxels*sizeof(float));
    vH = (float*)malloc(nVoxels*sizeof(float));
	wH = (float*)malloc(nVoxels*sizeof(float));
    rH = (float*)malloc(nVoxels*sizeof(float));
	epsH = (float*)malloc(nVoxels*sizeof(float));
	nListH = (int*)malloc(nVoxels*Q*sizeof(int));
	voxelTypeH = (int*)malloc(nVoxels*sizeof(int));
	streamIndexH = (int*)malloc(nVoxels*Q*sizeof(int));
	spheresH = (sphere*)malloc(nSpheres*sizeof(sphere));
			
	// allocate array memory (device):
	cudaMalloc((void **) &u, nVoxels*sizeof(float));
	cudaMalloc((void **) &v, nVoxels*sizeof(float));
	cudaMalloc((void **) &w, nVoxels*sizeof(float));
	cudaMalloc((void **) &r, nVoxels*sizeof(float));
	cudaMalloc((void **) &f1, nVoxels*Q*sizeof(float));
	cudaMalloc((void **) &f2, nVoxels*Q*sizeof(float));
	cudaMalloc((void **) &nList, nVoxels*Q*sizeof(int));
	cudaMalloc((void **) &streamIndex, nVoxels*Q*sizeof(int));	
	cudaMalloc((void **) &spheres, nSpheres*sizeof(sphere));
	cudaMalloc((void **) &eps, nVoxels*sizeof(float));
	cudaMalloc((void **) &pID, nVoxels*sizeof(int));
	// radix-sort data
	if (binsFlag) {	
		cudaMalloc((void **) &radix.particleCellIDs, nSpheres*sizeof(int));
		cudaMalloc((void **) &radix.particleIndices, nSpheres*sizeof(int));
		cudaMalloc((void **) &radix.cellStart, radix.nCells*sizeof(int));
		cudaMalloc((void **) &radix.cellEnd, radix.nCells*sizeof(int));		
		cudaMalloc((void **) &radix.cellMap, radix.nCells*26*sizeof(int));
		cudaMalloc((void **) &radix.newParticleIndices, nSpheres*sizeof(int));
		const int nContactSlots = nSpheres * radix.maxContactNbrs;
		cudaMalloc((void **) &radix.contactPartnerID, nContactSlots*sizeof(int));
		cudaMalloc((void **) &radix.contactDeltaT, nContactSlots*sizeof(float3));
		// initialize contactPartnerID and contactDeltaT arrays using thrust
		thrust::device_ptr<int> th_partners(radix.contactPartnerID);
		thrust::fill(th_partners, th_partners + nContactSlots, -1);
		cudaMemset(radix.contactDeltaT, 0, nContactSlots*sizeof(float3));
	}
}



// --------------------------------------------------------
// Allocate force arrays:
// --------------------------------------------------------

void class_scsp_psm_D3Q19::allocate_forces()
{
	// allocate force arrays (device):
	cudaMalloc((void **) &Fx, nVoxels*sizeof(float));
	cudaMalloc((void **) &Fy, nVoxels*sizeof(float));
	cudaMalloc((void **) &Fz, nVoxels*sizeof(float));
	forceFlag = true;
}



// --------------------------------------------------------
// Deallocate arrays:
// --------------------------------------------------------

void class_scsp_psm_D3Q19::deallocate()
{
	// free array memory (host):
	free(uH);
	free(vH);
	free(wH);
	free(rH);
	free(epsH);
	free(nListH);
	free(voxelTypeH);
	free(streamIndexH);	
	free(spheresH);
			
	// free array memory (device):
	cudaFree(u);
	cudaFree(v);
	cudaFree(w);
	cudaFree(r);
	cudaFree(f1);
	cudaFree(f2);
	cudaFree(nList);
	cudaFree(streamIndex);
	cudaFree(spheres);
	cudaFree(eps);
	cudaFree(pID);
	// fluid force arrays
	if (forceFlag) {
		cudaFree(Fx);
		cudaFree(Fy);
		cudaFree(Fz);
	}
	// radix-sort data
	if (binsFlag) {
		cudaFree(radix.particleCellIDs);
		cudaFree(radix.particleIndices);
		cudaFree(radix.cellStart);
		cudaFree(radix.cellEnd);
		cudaFree(radix.cellMap);
		cudaFree(radix.newParticleIndices);
		cudaFree(radix.contactPartnerID);
		cudaFree(radix.contactDeltaT);
	}		
}



// --------------------------------------------------------
// Copy arrays from host to device:
// --------------------------------------------------------

void class_scsp_psm_D3Q19::memcopy_host_to_device()
{
    cudaMemcpy(u, uH, sizeof(float)*nVoxels, cudaMemcpyHostToDevice);
	cudaMemcpy(v, vH, sizeof(float)*nVoxels, cudaMemcpyHostToDevice);
	cudaMemcpy(w, wH, sizeof(float)*nVoxels, cudaMemcpyHostToDevice);
	cudaMemcpy(r, rH, sizeof(float)*nVoxels, cudaMemcpyHostToDevice);
	cudaMemcpy(nList, nListH, sizeof(int)*nVoxels*Q, cudaMemcpyHostToDevice);
	cudaMemcpy(streamIndex, streamIndexH, sizeof(int)*nVoxels*Q, cudaMemcpyHostToDevice);
	cudaMemcpy(spheres, spheresH, sizeof(sphere)*nSpheres, cudaMemcpyHostToDevice);
}



// --------------------------------------------------------
// Copy arrays from device to host:
// --------------------------------------------------------

void class_scsp_psm_D3Q19::memcopy_device_to_host()
{
    cudaMemcpy(rH, r, sizeof(float)*nVoxels, cudaMemcpyDeviceToHost);
	cudaMemcpy(uH, u, sizeof(float)*nVoxels, cudaMemcpyDeviceToHost);
	cudaMemcpy(vH, v, sizeof(float)*nVoxels, cudaMemcpyDeviceToHost);
	cudaMemcpy(wH, w, sizeof(float)*nVoxels, cudaMemcpyDeviceToHost);
	cudaMemcpy(epsH, eps, sizeof(float)*nVoxels, cudaMemcpyDeviceToHost);
	cudaMemcpy(spheresH, spheres, sizeof(sphere)*nSpheres, cudaMemcpyDeviceToHost);
}











// **********************************************************************************************
// Initialization Stuff...
// **********************************************************************************************










// --------------------------------------------------------
// Initialize lattice as a "box":
// --------------------------------------------------------

void class_scsp_psm_D3Q19::create_lattice_box()
{
	GetPot inputParams("input.dat");		
	int flowDir = inputParams("Lattice/flowDir",0);
	int xLBC = inputParams("Lattice/xLBC",0);
	int xUBC = inputParams("Lattice/xUBC",0);
	int yLBC = inputParams("Lattice/yLBC",0);
	int yUBC = inputParams("Lattice/yUBC",0);
	int zLBC = inputParams("Lattice/zLBC",0);
	int zUBC = inputParams("Lattice/zUBC",0);		
	build_box_lattice_D3Q19(nVoxels,flowDir,Nx,Ny,Nz,
	                        xLBC,xUBC,yLBC,yUBC,zLBC,zUBC,
							voxelTypeH,nListH);
}



// --------------------------------------------------------
// Initialize lattice as a "box" with periodic BC's:
// --------------------------------------------------------

void class_scsp_psm_D3Q19::create_lattice_box_periodic()
{
	build_box_lattice_D3Q19(nVoxels,Nx,Ny,Nz,voxelTypeH,nListH);
}



// --------------------------------------------------------
// Initialize lattice as a "box" set up for shear flow
// in the x-direction:
// --------------------------------------------------------

void class_scsp_psm_D3Q19::create_lattice_box_shear()
{
	build_box_lattice_shear_D3Q19(nVoxels,Nx,Ny,Nz,voxelTypeH,nListH);
}



// --------------------------------------------------------
// Initialize lattice as a "box" set up for slit flow
// in the x-direction (plane poiseuille):
// --------------------------------------------------------

void class_scsp_psm_D3Q19::create_lattice_box_slit()
{
	build_box_lattice_slit_D3Q19(nVoxels,Nx,Ny,Nz,voxelTypeH,nListH);
}



// --------------------------------------------------------
// Initialize lattice as a "box" set up for channel flow
// in the x-direction:
// --------------------------------------------------------

void class_scsp_psm_D3Q19::create_lattice_box_channel()
{
	build_box_lattice_channel_D3Q19(nVoxels,Nx,Ny,Nz,voxelTypeH,nListH);
}



// --------------------------------------------------------
// Build the streamIndex[] array for PULL streaming:
// --------------------------------------------------------

void class_scsp_psm_D3Q19::stream_index_pull()
{
	stream_index_pull_D3Q19(nVoxels,nListH,streamIndexH);
}



// --------------------------------------------------------
// Setters for host arrays:
// --------------------------------------------------------


void class_scsp_psm_D3Q19::set_pbcFlag(int x, int y, int z)
{
	pbcFlag.x = x; pbcFlag.y = y; pbcFlag.z = z;
}

void class_scsp_psm_D3Q19::setNu(float val)
{
	nu = val;
}

void class_scsp_psm_D3Q19::setU(int i, float val)
{
	uH[i] = val;
}

void class_scsp_psm_D3Q19::setV(int i, float val)
{
	vH[i] = val;
}

void class_scsp_psm_D3Q19::setW(int i, float val)
{
	wH[i] = val;
}

void class_scsp_psm_D3Q19::setR(int i, float val)
{
	rH[i] = val;
}



// --------------------------------------------------------
// Getters for host arrays:
// --------------------------------------------------------

float class_scsp_psm_D3Q19::getU(int i)
{
	return uH[i];
}

float class_scsp_psm_D3Q19::getV(int i)
{
	return vH[i];
}

float class_scsp_psm_D3Q19::getW(int i)
{
	return wH[i];
}

float class_scsp_psm_D3Q19::getR(int i)
{
	return rH[i];
}

float class_scsp_psm_D3Q19::getTotalParticleVolume()
{
	float sumV = 0.0f;
	for (int i=0; i<nSpheres; i++) sumV += spheresH[i].vol;
	return sumV;
}














// **********************************************************************************************
// Setters for spheres:
// **********************************************************************************************













void class_scsp_psm_D3Q19::set_sphere_position(int i, float x, float y, float z)
{
	spheresH[i].r.x = x;
	spheresH[i].r.y = y;
	spheresH[i].r.z = z;
}

void class_scsp_psm_D3Q19::set_sphere_radius(int i, float r)
{
	spheresH[i].rad = r;
	spheresH[i].vol = 4.0f*M_PI*r*r*r/3.0f;
	spheresH[i].mass = rhoL*spheresH[i].vol;         // assume density = liquid density
	spheresH[i].I = 2.0f*spheresH[i].mass*r*r/5.0f;  // moment of inertia
	spheresH[i].wallContactHist = make_float3(0.0f); // initialize wall contact history
}

void class_scsp_psm_D3Q19::zero_sphere_forces_velocities(int i)
{
	spheresH[i].f = make_float3(0.0f);
	spheresH[i].v = make_float3(0.0f);
	spheresH[i].t = make_float3(0.0f);
	spheresH[i].L = make_float3(0.0f);
	spheresH[i].w = make_float3(0.0f);	
}

void class_scsp_psm_D3Q19::zero_all_sphere_forces_velocities()
{
	for (int i=0; i<nSpheres; i++) {
		spheresH[i].f = make_float3(0.0f);
		spheresH[i].v = make_float3(0.0f);
		spheresH[i].t = make_float3(0.0f);
		spheresH[i].L = make_float3(0.0f);
		spheresH[i].w = make_float3(0.0f);	
	}	
}

void class_scsp_psm_D3Q19::set_all_sphere_radii_uniform(float r)
{
	for (int i=0; i<nSpheres; i++) {
		spheresH[i].rad = r;
		spheresH[i].vol = 4.0f*M_PI*r*r*r/3.0f;
		spheresH[i].mass = rhoL*spheresH[i].vol;         // assume density = liquid density
		spheresH[i].I = 2.0f*spheresH[i].mass*r*r/5.0f;  // moment of inertia
		spheresH[i].wallContactHist = make_float3(0.0f); // initialize wall contact history
	}	
}

void class_scsp_psm_D3Q19::set_all_sphere_radii_gaussian(float r, float stddevR)
{
	// output file:
	ofstream outfile;
	std::stringstream filenamecombine;
	filenamecombine << "vtkoutput/" << "distribution_Radii.dat";
	string filename = filenamecombine.str();
	outfile.open(filename.c_str(), ios::out | ios::app);
	// random number generator:
	std::default_random_engine generator;
	std::normal_distribution<double> distribution(r,stddevR);
	// loop over spheres:
	for (int i=0; i<nSpheres; i++) {
		float r_i = distribution(generator);
		set_sphere_radius(i,r_i);
		outfile << fixed << setprecision(5) << r_i << endl;
	}
	outfile.close();
}

void class_scsp_psm_D3Q19::set_all_sphere_radii_gaussian_bidisperse(int N1, int N2, float r1, float r2, float stddevR1, float stddevR2)
{
	// make sure N1+N2 = nSpheres
	if (N1+N2 != nSpheres) cout << "WRONG number of sphere populations in bimodal gaussian distribution!!!" << endl;
	
	// output file:
	ofstream outfile;
	std::stringstream filenamecombine;
	filenamecombine << "vtkoutput/" << "distribution_Radii.dat";
	string filename = filenamecombine.str();
	outfile.open(filename.c_str(), ios::out | ios::app);
	
	// random number generator for type 1:
	std::default_random_engine generator1;
	std::normal_distribution<double> distribution1(r1,stddevR1);
	
	// loop over spheres type 1:
	for (int i=0; i<N1; i++) {
		float r_i = distribution1(generator1);
		if (r_i < 1.5) r_i = 1.5;
		set_sphere_radius(i,r_i);
		outfile << fixed << setprecision(5) << r_i << endl;
	}
	
	// random number generator for type 2:
	std::default_random_engine generator2;
	std::normal_distribution<double> distribution2(r2,stddevR2);
	
	// loop over spheres type 2:
	for (int i=N1; i<(N1+N2); i++) {
		float r_i = distribution2(generator2);
		if (r_i < 1.5) r_i = 1.5;
		set_sphere_radius(i,r_i);
		outfile << fixed << setprecision(5) << r_i << endl;
	}
	
	// close file
	outfile.close();
}












// **********************************************************************************************
// Set spheres' positions:
// **********************************************************************************************












void class_scsp_psm_D3Q19::randomize_spheres(float sepWall)
{	
	for (int i=0; i<nSpheres; i++) {
		// get random position
		float3 shift = make_float3(0.0);
		shift.x = (float)rand()/RAND_MAX*Box.x;
		shift.y = (float)rand()/RAND_MAX*Box.y;
		shift.z = sepWall + (float)rand()/RAND_MAX*(Box.z-2.0*sepWall);
		// assign position to sphere
		spheresH[i].r = shift;
	}
}




void class_scsp_psm_D3Q19::randomize_spheres_no_overlap(float sepMin, float sepWall)
{	
	// randomly position spheres, without overlapping previous spheres:
	float3* sphereCOM = (float3*)malloc(nSpheres*sizeof(float3));
	
	for (int i=0; i<nSpheres; i++) {
		
		sphereCOM[i] = make_float3(0.0);
		float3 shift = make_float3(0.0);		
		bool tooClose = true;
		
		while (tooClose) {
			
			// reset tooClose to false
			tooClose = false;
			
			// get random position
			shift.x = (float)rand()/RAND_MAX*Box.x;
			shift.y = (float)rand()/RAND_MAX*Box.y;
			shift.z = sepWall + (float)rand()/RAND_MAX*(Box.z-2.0*sepWall);
			
			// check with other spheres
			for (int j=0; j<i; j++) {
				float sep = calc_separation_pbc(shift,sphereCOM[j]);
				sep -= (spheresH[i].rad + spheresH[j].rad);
                if (sep < sepMin) 
                {
                    tooClose = true;
                    break;
                }
			}			
		}
		
		sphereCOM[i] = shift;		
		spheresH[i].r = shift;
		
	}	
}













// **********************************************************************************************
// Adjust fluid density inside spheres to match 'rhoSphere':
// **********************************************************************************************













void class_scsp_psm_D3Q19::adjust_fluid_density_inside_spheres()
{	
	
	const float delta = 0.5f;   // interface half-width
	
	// loop over lattice:
	for (int i=0; i<Nx; i++) {
		for (int j=0; j<Ny; j++) {
			for (int k=0; k<Nz; k++) {				
				int ndx = k*Nx*Ny + j*Nx + i;
				float3 r_voxel = make_float3(float(i), float(j), float(k));
				float rho_current = rH[ndx];
				
				// loop over spheres:
				for (int s=0; s<nSpheres; s++) {
			
					// distance between lattice site and sphere coords
		            sphere p = spheresH[s];
					float3 dr = r_voxel - p.r;
						
					// correct for PBC's
					dr -= roundf(dr/Box)*Box*pbcFlag;			
					float dist = length(dr);
			
					// if lattice site is inside sphere, adjust rho accordingly:			
					if (dist <= p.rad - delta) {
						setR(ndx,rhoSphere);
					}
					else if (dist <= p.rad + delta) {
						float eps = 0.5f*(1.0f - (dist - p.rad)/delta);
						float rho = eps*rhoSphere + (1.0-eps)*rho_current;
						setR(ndx,rho);
					}
				}
			}
		}
	}
	
}



// --------------------------------------------------------
// calculate separation distance using PBCs:
// --------------------------------------------------------

float class_scsp_psm_D3Q19::calc_separation_pbc(float3 r1, float3 r2)
{
	float3 dr = r1 - r2;
	dr -= roundf(dr/Box)*Box;
	return length(dr);
}













// **********************************************************************************************
// Take step forward for the PSM method:
// **********************************************************************************************













void class_scsp_psm_D3Q19::stepPSM_verlet_shear(float shearVel, int nBlocks, int nThreads)
{
	
	// first velocity-Verlet half-step for the spheres:
	update_spheres_verlet_1(nBlocks,nThreads);
	cudaDeviceSynchronize();
	
	// zero forces for both LBM and spheres:
	//zero_forces(nBlocks,nThreads);
	zero_sphere_forces_torques(nBlocks,nThreads);
	cudaDeviceSynchronize();
	
	// particle-particle interactions:
	radix_sphere_interactions_with_friction(nBlocks,nThreads);
	
	// map particles to the LBM lattice:
	map_particles_to_lattice(nBlocks,nThreads);
	cudaDeviceSynchronize();
	
	// update fluid:
	stream_collide_save(nBlocks,nThreads);
	set_boundary_shear_velocity(-shearVel,shearVel,nBlocks,nThreads);
	
	// second velocity-Verlet half-step for the spheres:
	update_spheres_verlet_2(nBlocks,nThreads);
	
}



void class_scsp_psm_D3Q19::stepPSM_verlet_scmp_shear(float shearVel, int nBlocks, int nThreads)
{
	
	// first velocity-Verlet half-step for the spheres:
	update_spheres_verlet_1(nBlocks,nThreads);
	cudaDeviceSynchronize();
	
	// zero forces for both LBM and spheres:
	zero_forces(nBlocks,nThreads);
	zero_sphere_forces_torques(nBlocks,nThreads);
	cudaDeviceSynchronize();
	
	// particle-particle interactions:
	radix_sphere_interactions_with_friction(nBlocks,nThreads);
	
	// map particles to the LBM lattice:
	map_particles_to_lattice(nBlocks,nThreads);
	cudaDeviceSynchronize();
	
	// update fluid with scmp algorithm:
	scmp_Shan_Chen_Combined_Forces(nBlocks,nThreads);
	stream_collide_save_forcing(nBlocks,nThreads);
	set_boundary_shear_velocity(-shearVel,shearVel,nBlocks,nThreads);
	
	// second velocity-Verlet half-step for the spheres:
	update_spheres_verlet_2(nBlocks,nThreads);
	
}



void class_scsp_psm_D3Q19::stepPSM_verlet_scmp_slit(float bodyForx, int nBlocks, int nThreads)
{
	
	// first velocity-Verlet half-step for the spheres:
	update_spheres_verlet_1(nBlocks,nThreads);
	cudaDeviceSynchronize();
	
	// zero forces for both LBM and spheres:
	zero_forces(nBlocks,nThreads);
	zero_sphere_forces_torques(nBlocks,nThreads);
	cudaDeviceSynchronize();
	
	// particle-particle interactions:
	radix_sphere_interactions_with_friction(nBlocks,nThreads);
	
	// particle-wall interactions:
	sphere_wall_forces_zdir(nBlocks,nThreads);
	
	// map particles to the LBM lattice:
	map_particles_to_lattice(nBlocks,nThreads);
	cudaDeviceSynchronize();
	
	// update fluid with scmp algorithm:
	add_body_force(bodyForx,0.0,0.0,nBlocks,nThreads);
	scmp_Shan_Chen_Combined_Forces(nBlocks,nThreads);
	stream_collide_save_forcing(nBlocks,nThreads);
	
	// set wall boundary velocity to zero (also necessary to keep the fluid in contact with wall)
	set_boundary_shear_velocity(0.000,0.000,nBlocks,nThreads);
	
	// second velocity-Verlet half-step for the spheres:
	update_spheres_verlet_2(nBlocks,nThreads);
	
}



void class_scsp_psm_D3Q19::stepPSM_verlet_scsp_slit(float bodyForx, int nBlocks, int nThreads)
{
	
	// first velocity-Verlet half-step for the spheres:
	update_spheres_verlet_1(nBlocks,nThreads);
	cudaDeviceSynchronize();
	
	// zero forces for both LBM and spheres:
	zero_forces(nBlocks,nThreads);
	zero_sphere_forces_torques(nBlocks,nThreads);
	cudaDeviceSynchronize();
	
	// particle-particle interactions:
	radix_sphere_interactions_with_friction(nBlocks,nThreads);
	
	// particle-wall interactions:
	sphere_wall_forces_zdir(nBlocks,nThreads);
	
	// map particles to the LBM lattice:
	map_particles_to_lattice_2(nBlocks,nThreads);
	//map_particles_to_lattice(nBlocks,nThreads);
	cudaDeviceSynchronize();
	
	// update fluid with scmp algorithm:
	add_body_force(bodyForx,0.0,0.0,nBlocks,nThreads);
	stream_collide_save_forcing(nBlocks,nThreads);
	
	// set wall boundary velocity to zero (also necessary to keep the fluid in contact with wall)
	set_boundary_shear_velocity(0.000,0.000,nBlocks,nThreads);
	
	// second velocity-Verlet half-step for the spheres:
	update_spheres_verlet_2(nBlocks,nThreads);
	
}



void class_scsp_psm_D3Q19::stepPSM_verlet_relax_particles(int nBlocks, int nThreads)
{
	
	// first velocity-Verlet half-step for the spheres:
	update_spheres_verlet_1(nBlocks,nThreads);
	cudaDeviceSynchronize();
	
	// zero forces and velocities for spheres:
	zero_sphere_forces_torques_velocities(nBlocks,nThreads);
	cudaDeviceSynchronize();
	
	// particle-particle interactions:
	radix_sphere_interactions_relaxation(nBlocks,nThreads);
	
	// particle-wall interactions:
	sphere_wall_forces_zdir(nBlocks,nThreads);	
	
	// second velocity-Verlet half-step for the spheres:
	update_spheres_verlet_2(nBlocks,nThreads);
	
}















// **********************************************************************************************
// Calls to CUDA kernels for main calculations
// **********************************************************************************************














// --------------------------------------------------------
// Call to "scsp_initial_equilibrium_D3Q19" kernel:
// --------------------------------------------------------

void class_scsp_psm_D3Q19::initial_equilibrium(int nBlocks, int nThreads)
{
	scsp_psm_initial_equilibrium_D3Q19 
	<<<nBlocks,nThreads>>> (f1,r,u,v,w,nVoxels);
}



// --------------------------------------------------------
// Call to "scsp_psm_map_particles_to_lattice_D3Q19" kernel:
// --------------------------------------------------------

void class_scsp_psm_D3Q19::map_particles_to_lattice(int nBlocks, int nThreads)
{
	scsp_psm_map_particles_to_lattice_D3Q19 
	<<<nBlocks,nThreads>>> (eps,pID,spheres,nSpheres,Nx,Ny,Nz,nVoxels,Box,pbcFlag);
}



// --------------------------------------------------------
// Call to "scsp_psm_map_particles_to_lattice_D3Q19" kernel:
// --------------------------------------------------------

void class_scsp_psm_D3Q19::map_particles_to_lattice_2(int nBlocks, int nThreads)
{
	// 1st: reset arrays:
	psm_zero_particle_mapping_arrays_D3Q19
	<<<nBlocks,nThreads>>> (eps,pID,nVoxels);
	cudaDeviceSynchronize();
	
	// 2nd: map arrays:
	scsp_psm_map_particles_to_lattice_2_D3Q19 
	<<<nBlocks,nThreads>>> (eps,pID,spheres,nSpheres,Nx,Ny,Nz,Box,pbcFlag);
}



// --------------------------------------------------------
// Call to "zero_sphere_forces_torques" kernel:
// --------------------------------------------------------

void class_scsp_psm_D3Q19::zero_sphere_forces_torques(int nBlocks, int nThreads)
{
	zero_sphere_forces_torques_D3Q19 
	<<<nBlocks,nThreads>>> (spheres,nSpheres);
}



// --------------------------------------------------------
// Call to "zero_sphere_forces_torques_velocities_D3Q19" kernel:
// --------------------------------------------------------

void class_scsp_psm_D3Q19::zero_sphere_forces_torques_velocities(int nBlocks, int nThreads)
{
	zero_sphere_forces_torques_velocities_D3Q19 
	<<<nBlocks,nThreads>>> (spheres,nSpheres);
}



// --------------------------------------------------------
// Call to "sphere_wall_forces_zdir_PSM" kernel:
// --------------------------------------------------------

void class_scsp_psm_D3Q19::sphere_wall_forces_zdir(int nBlocks, int nThreads)
{
	sphere_wall_forces_zdir_PSM 
	<<<nBlocks,nThreads>>> (spheres,dem,dt,nSpheres,Box);
}



// --------------------------------------------------------
// Call to "scsp_stream_collide_save_D3Q19" kernel:
// --------------------------------------------------------

void class_scsp_psm_D3Q19::stream_collide_save(int nBlocks, int nThreads)
{
	scsp_psm_stream_collide_save_D3Q19 
	<<<nBlocks,nThreads>>> (f1,f2,r,u,v,w,eps,pID,streamIndex,spheres,nu,Nx,Ny,Nz,nVoxels,Box,pbcFlag);
	float* temp = f1;
	f1 = f2;
	f2 = temp;
}



// --------------------------------------------------------
// Call to "scsp_stream_collide_save_forcing_D3Q19" kernel:
// --------------------------------------------------------

void class_scsp_psm_D3Q19::stream_collide_save_forcing(int nBlocks, int nThreads)
{
	if (!forceFlag) cout << "Warning: LBM force arrays have not been initialized" << endl;
	scsp_psm_stream_collide_save_forcing_D3Q19 
	<<<nBlocks,nThreads>>> (f1,f2,r,u,v,w,Fx,Fy,Fz,eps,pID,streamIndex,spheres,nu,Nx,Ny,Nz,nVoxels,Box,pbcFlag);
	float* temp = f1;
	f1 = f2;
	f2 = temp;
}



// --------------------------------------------------------
// Call to "scmp_psm_Shan_Chen_Forces_D3Q19" kernel:
// --------------------------------------------------------

void class_scsp_psm_D3Q19::scmp_Shan_Chen_Forces(int nBlocks, int nThreads)
{
	if (!forceFlag) cout << "Warning: LBM force arrays have not been initialized" << endl;
	scmp_psm_Shan_Chen_Forces_D3Q19 
	<<<nBlocks,nThreads>>> (f1,r,Fx,Fy,Fz,nList,nVoxels,G);
}



// --------------------------------------------------------
// Call to "scmp_psm_Shan_Chen_Combined_Forces_D3Q19" kernel:
// --------------------------------------------------------

void class_scsp_psm_D3Q19::scmp_Shan_Chen_Combined_Forces(int nBlocks, int nThreads)
{
	if (!forceFlag) cout << "Warning: LBM force arrays have not been initialized" << endl;
	scmp_psm_Shan_Chen_Combined_Forces_D3Q19 
	<<<nBlocks,nThreads>>> (f1,r,Fx,Fy,Fz,eps,pID,nList,spheres,Nx,Ny,Nz,nVoxels,rhoSphere,G,Box,pbcFlag);
}



// --------------------------------------------------------
// Call to "set_boundary_shear_velocity_D3Q19" kernel:
// NOTE: This should be called AFTER the collide-streaming
//       step.  It should be the last calculation for the 
//       fluid update.  
// --------------------------------------------------------

void class_scsp_psm_D3Q19::set_boundary_shear_velocity(float uBot, float uTop, int nBlocks, int nThreads)
{
	scsp_psm_set_boundary_shear_velocity_D3Q19 
	<<<nBlocks,nThreads>>> (uBot,uTop,f1,u,v,w,r,Nx,Ny,Nz,nVoxels);
}



// --------------------------------------------------------
// Call to "set_boundary_shear_velocity_D3Q19" kernel:
// --------------------------------------------------------

void class_scsp_psm_D3Q19::update_spheres_verlet_1(int nBlocks, int nThreads)
{
	update_sphere_position_orientation_verlet_1_D3Q19 
	<<<nBlocks,nThreads>>> (spheres,dt,Box,pbcFlag,nSpheres);
}



// --------------------------------------------------------
// Call to "set_boundary_shear_velocity_D3Q19" kernel:
// --------------------------------------------------------

void class_scsp_psm_D3Q19::update_spheres_verlet_2(int nBlocks, int nThreads)
{
	update_sphere_position_orientation_verlet_2_D3Q19 
	<<<nBlocks,nThreads>>> (spheres,dt,nSpheres);
}



// --------------------------------------------------------
// Call to kernel that builds the cellMap array for radix-sorting:
// --------------------------------------------------------

void class_scsp_psm_D3Q19::build_cellMap_radix(int nBlocks, int nThreads)
{
	if (nSpheres > 1) {
		if (!binsFlag) cout << "Warning: particle bin arrays have not been initialized" << endl;	
		build_radix_cellMap_PSM
		<<<nBlocks,nThreads>>> (radix);			
	}	
}



// --------------------------------------------------------
// Call to kernel that calculates pairwise sphere forces
// using radix-sort:
// --------------------------------------------------------

void class_scsp_psm_D3Q19::radix_sphere_interactions_with_friction(int nBlocks, int nThreads)
{
	if (nSpheres > 1) {
		
		if (!binsFlag) cout << "Warning: particle radix arrays have not been initialized" << endl;								
		
		// calculate new cell hashes and reset particle indices
		calculate_radix_cellIDs_per_sphere_PSM
		<<<nBlocks,nThreads>>> (spheres,radix,Box,nSpheres);
		cudaDeviceSynchronize();
		
		// sort sphere indices by their updated cell hash
	    thrust::device_ptr<int> th_hashes_ptr(radix.particleCellIDs);
	    thrust::device_ptr<int> th_indices_ptr(radix.particleIndices);    
	    thrust::sort_by_key(th_hashes_ptr, th_hashes_ptr + nSpheres, th_indices_ptr);
		cudaDeviceSynchronize();
		
		// reset cell start & end indices to -1 every step
		cudaMemset(radix.cellStart, -1, radix.nCells*sizeof(int));
		cudaMemset(radix.cellEnd,   -1, radix.nCells*sizeof(int));
		cudaDeviceSynchronize();
		
		// find starting and ending indices for occupied cells
		calculate_radix_cell_offsets_PSM
		<<<nBlocks,nThreads>>> (spheres,radix,nSpheres);
		cudaDeviceSynchronize();
		
		// calculate pairwise sphere forces		
		sphere_interactions_with_friction_radix_PSM
		<<<nBlocks,nThreads>>> (spheres,radix,dem,nSpheres,Box,pbcFlag);
		cudaDeviceSynchronize();
		
		// clear contact slots for sphere pairs that have separated
		cleanup_separated_sphere_contacts_PSM
		<<<nBlocks,nThreads>>> (spheres,radix,nSpheres,Box,pbcFlag);
		cudaDeviceSynchronize();
		
	}	
	
}



// --------------------------------------------------------
// Call to kernel that calculates pairwise sphere forces
// using radix-sort:
// --------------------------------------------------------

void class_scsp_psm_D3Q19::radix_sphere_interactions_relaxation(int nBlocks, int nThreads)
{
	if (nSpheres > 1) {
		
		if (!binsFlag) cout << "Warning: particle radix arrays have not been initialized" << endl;								
		
		// calculate new cell hashes and reset particle indices
		calculate_radix_cellIDs_per_sphere_PSM
		<<<nBlocks,nThreads>>> (spheres,radix,Box,nSpheres);
		cudaDeviceSynchronize();
		
		// sort sphere indices by their updated cell hash
	    thrust::device_ptr<int> th_hashes_ptr(radix.particleCellIDs);
	    thrust::device_ptr<int> th_indices_ptr(radix.particleIndices);    
	    thrust::sort_by_key(th_hashes_ptr, th_hashes_ptr + nSpheres, th_indices_ptr);
		cudaDeviceSynchronize();
		
		// reset cell start & end indices to -1 every step
		cudaMemset(radix.cellStart, -1, radix.nCells*sizeof(int));
		cudaMemset(radix.cellEnd,   -1, radix.nCells*sizeof(int));
		cudaDeviceSynchronize();
		
		// find starting and ending indices for occupied cells
		calculate_radix_cell_offsets_PSM
		<<<nBlocks,nThreads>>> (spheres,radix,nSpheres);
		cudaDeviceSynchronize();
		
		// calculate pairwise sphere forces		
		sphere_interactions_relaxation_radix_PSM
		<<<nBlocks,nThreads>>> (spheres,radix,dem,nSpheres,Box,pbcFlag);
		cudaDeviceSynchronize();
		
		// clear contact slots for sphere pairs that have separated
		cleanup_separated_sphere_contacts_PSM
		<<<nBlocks,nThreads>>> (spheres,radix,nSpheres,Box,pbcFlag);
		cudaDeviceSynchronize();
		
	}	
	
}









//    ADD IN FUNCTION THAT RE-ORDERS SPHERE ARRAYS (SEE MY OTHER CODE) !!!!!!
//    re-ordering should not occur every time step (just every output step)







/*


// --------------------------------------------------------
// Call to "set_boundary_slit_velocity_D3Q19" kernel:
// NOTE: This should be called AFTER the collide-streaming
//       step.  It should be the last calculation for the 
//       fluid update.  
// --------------------------------------------------------

void class_scsp_psm_D3Q19::set_boundary_slit_velocity(float uWall, int nBlocks, int nThreads)
{
	scsp_set_boundary_slit_velocity_D3Q19 
	<<<nBlocks,nThreads>>> (uWall,f1,u,v,w,r,Nx,Ny,Nz,nVoxels);
}



// --------------------------------------------------------
// Call to "scsp_set_channel_wall_velocity_D3Q19" kernel:
// NOTE: This should be called AFTER the collide-streaming
//       step.  It should be the last calculation for the 
//       fluid update.  
// --------------------------------------------------------

void class_scsp_psm_D3Q19::set_channel_wall_velocity(float uWall, int nBlocks, int nThreads)
{
	scsp_set_channel_wall_velocity_D3Q19 
	<<<nBlocks,nThreads>>> (uWall,f1,u,v,w,r,Nx,Ny,Nz,nVoxels);
}



// --------------------------------------------------------
// Call to "scsp_set_boundary_slit_density_D3Q19" kernel:
// NOTE: This should be called AFTER the collide-streaming
//       step.  It should be the last calculation for the 
//       fluid update.  
// --------------------------------------------------------

void class_scsp_psm_D3Q19::set_boundary_slit_density(int nBlocks, int nThreads)
{
	scsp_set_boundary_slit_density_D3Q19 
	<<<nBlocks,nThreads>>> (f1,Nx,Ny,Nz,nVoxels);
}



// --------------------------------------------------------
// Call to "scsp_set_boundary_duct_density_D3Q19" kernel:
// NOTE: This should be called AFTER the collide-streaming
//       step.  It should be the last calculation for the 
//       fluid update.  
// --------------------------------------------------------

void class_scsp_psm_D3Q19::set_boundary_duct_density(int nBlocks, int nThreads)
{
	scsp_set_boundary_duct_density_D3Q19 
	<<<nBlocks,nThreads>>> (f1,Nx,Ny,Nz,nVoxels);
}


*/



// --------------------------------------------------------
// Call to "psm_zero_forces_D3Q19" kernel:
// --------------------------------------------------------

void class_scsp_psm_D3Q19::zero_forces(int nBlocks, int nThreads)
{
	if (!forceFlag) cout << "Warning: LBM force arrays have not been initialized" << endl;
	psm_zero_forces_D3Q19 
	<<<nBlocks,nThreads>>> (Fx,Fy,Fz,nVoxels);
}



// --------------------------------------------------------
// Call to "scsp_psm_add_body_force_D3Q19" kernel:
// --------------------------------------------------------

void class_scsp_psm_D3Q19::add_body_force(float bx, float by, float bz, int nBlocks, int nThreads)
{
	if (!forceFlag) cout << "Warning: LBM force arrays have not been initialized" << endl;
	scsp_psm_add_body_force_D3Q19 
	<<<nBlocks,nThreads>>> (bx,by,bz,Fx,Fy,Fz,nVoxels);
}



// --------------------------------------------------------
// Call to "scsp_add_body_forces_D3Q19" kernel:
// --------------------------------------------------------

void class_scsp_psm_D3Q19::add_body_force_kolmogorov(float Fo, int nBlocks, int nThreads)
{
	/*
	if (!forceFlag) cout << "Warning: LBM force arrays have not been initialized" << endl;
	scsp_add_body_force_kolmogorov_D3Q19 
	<<<nBlocks,nThreads>>> (Fo,Fx,Fy,Fz,nVoxels,Nx,Ny,Nz);
	*/
}













// **********************************************************************************************
// Input/output calls
// **********************************************************************************************















// --------------------------------------------------------
// Write VTK output: structured with u[], v[], w[], r[]:
// --------------------------------------------------------

void class_scsp_psm_D3Q19::vtk_structured_output_ruvw(std::string tagname, int tagnum,
                                                      int iskip, int jskip, int kskip, int precision)
{
	write_vtk_structured_grid(tagname,tagnum,Nx,Ny,Nz,epsH,uH,vH,wH,iskip,jskip,kskip,precision);
}



// --------------------------------------------------------
// Write VTK output for spheres:
// --------------------------------------------------------

void class_scsp_psm_D3Q19::vtk_output_spheres(std::string tagname, int tagnum)
{	
    // -----------------------------------
    //	Define the file location and name:
    // -----------------------------------

    ofstream outfile;
    std::stringstream filenamecombine;
    filenamecombine << "vtkoutput/" << tagname << "_" << tagnum << ".vtk";
    string filename = filenamecombine.str();
    outfile.open(filename.c_str(), ios::out | ios::app);

    // -----------------------------------
    //	Write the 'vtk' file header:
    // -----------------------------------

    string d = "   ";
    outfile << "# vtk DataFile Version 3.1" << endl;
    outfile << "VTK file containing particle data" << endl;
    outfile << "ASCII" << endl;
    outfile << " " << endl;
    outfile << "DATASET POLYDATA" << endl;
    outfile << " " << endl;
    outfile << "POINTS" << d << nSpheres << d << " float" << endl;

    // -----------------------------------
    //	Write the position data:
    // -----------------------------------

    for (int i=0; i<nSpheres; i++) {
        outfile << fixed << setprecision(3) << spheresH[i].r.x << d << 
			                                   spheresH[i].r.y << d << 
											   spheresH[i].r.z << endl;
    }

    // -----------------------------------
    //	write the radius data
    // -----------------------------------

    outfile << "POINT_DATA\t" << d << nSpheres << endl;
    outfile << "SCALARS radius float\n";
    outfile << "LOOKUP_TABLE default\n";

    for (int i=0; i<nSpheres; i++) {
        outfile << fixed << setprecision(3) << spheresH[i].rad << endl;
    }
	
    // -----------------------------------
    //	write the particle index data
    // -----------------------------------
		
    outfile << "SCALARS pindex int\n";
    outfile << "LOOKUP_TABLE default\n";

    for (int i=0; i<nSpheres; i++) {
		outfile << i << endl;
    }
	
    // -----------------------------------
    //	Close the file:
    // -----------------------------------

    outfile.close();
	
}













// **********************************************************************************************
// Analysis of data:
// **********************************************************************************************












// --------------------------------------------------------
// Calculate local particle volume fraction on each xy-plane
// (vs. z index) and write to file:
// --------------------------------------------------------

void class_scsp_psm_D3Q19::write_xy_plane_volume_fraction(std::string tagname, int tagnum, int precision)
{
	
    // -----------------------------------
    //	Define the file location and name:
    // -----------------------------------
	
	ofstream outfile;
	std::stringstream filenamecombine;
	filenamecombine << "vtkoutput/" << tagname << "_" << tagnum << ".dat";
	string filename = filenamecombine.str();
	outfile.open(filename.c_str(), ios::out | ios::trunc);
	
    // -----------------------------------
    //	Calculate local volume fraction:
    // -----------------------------------
	
	float planeVoxels = float(Nx * Ny);

	for (int k=0; k<Nz; k++) {
		float sumEps = 0.0;
		for (int j=0; j<Ny; j++) {
			for (int i=0; i<Nx; i++) {
				int ndx = k*Nx*Ny + j*Nx + i;
				sumEps += epsH[ndx];
			}
		}
		double phi_xy = sumEps/planeVoxels;
		outfile << k << "   " << fixed << setprecision(precision) << phi_xy << endl;
	}
	
    // -----------------------------------
    //	close file:
    // -----------------------------------
	
	outfile.close();
}












