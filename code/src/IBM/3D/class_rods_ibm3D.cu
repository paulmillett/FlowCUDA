 
# include "class_rods_ibm3D.cuh"
# include "../../IO/GetPot"
# include "../../Utils/eig3.cuh"
# include <math.h>
# include <iostream>
# include <iomanip>
# include <fstream>
# include <string>
# include <sstream>
# include <stdlib.h>
# include <time.h>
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

class_rods_ibm3D::class_rods_ibm3D()
{
	// get some parameters:
	GetPot inputParams("input.dat");
	
	// mesh attributes
	L0 = inputParams("IBM_RODS/L0",0.5);
	nRods = inputParams("IBM_RODS/nRods",1);
	nBeadsPerRod = inputParams("IBM_RODS/nBeadsPerRod",0);
	nBeads = nBeadsPerRod*nRods;
	
	// mechanical properties	
	repA = inputParams("IBM_RODS/repA",0.0);
	repD = inputParams("IBM_RODS/repD",0.0);
	lubforceMax = inputParams("IBM_RODS/lubforceMax",0.0);
	repWall = inputParams("IBM_RODS/repWall",0.0);
	fricWall = inputParams("IBM_RODS/fricWall",0.0);
	fricWall_smooth = inputParams("IBM_RODS/fricWall_smooth",0.0);
	fricWall_anchor = inputParams("IBM_RODS/fricWall_anchor",0.0);
	beadFmax = inputParams("IBM_RODS/beadFmax",1000.0);
	rodFmax = inputParams("IBM_RODS/rodFmax",1000.0);
	rodTmax = inputParams("IBM_RODS/rodTmax",1000.0);

	// domain attributes
	dt = inputParams("Time/dt",1.0);	
	N.x = inputParams("Lattice/Nx",1);
	N.y = inputParams("Lattice/Ny",1);
	N.z = inputParams("Lattice/Nz",1);
	Box.x = float(N.x);   // assume dx=1
	Box.y = float(N.y);
	Box.z = float(N.z);
	pbcFlag = make_int3(1,1,1);
	chRad = inputParams("Lattice/chRad",10.0);
			
	// if we need bins, do some calculations:
	binsFlag = false;
	if (nRods > 1) binsFlag = true;
	if (binsFlag) {		
		// linked-list cells data
		bins.sizeBins = inputParams("IBM_RODS/sizeBins",2.0);
		bins.binMax = inputParams("IBM_RODS/binMax",1);			
		bins.numBins.x = int(floor(N.x/bins.sizeBins));
	    bins.numBins.y = int(floor(N.y/bins.sizeBins));
	    bins.numBins.z = int(floor(N.z/bins.sizeBins));
		bins.nBins = bins.numBins.x*bins.numBins.y*bins.numBins.z;
		bins.nnbins = 26;
		// radix-sort data
		radix.sizeCells = inputParams("IBM_RODS/sizeBins",2.0);
		radix.cellMax = inputParams("IBM_RODS/binMax",1);
		radix.numCells.x = int(floor(N.x/radix.sizeCells));
	    radix.numCells.y = int(floor(N.y/radix.sizeCells));
	    radix.numCells.z = int(floor(N.z/radix.sizeCells));
		radix.nCells = radix.numCells.x*radix.numCells.y*radix.numCells.z;
		radix.nncells = 26;
	}	
}



// --------------------------------------------------------
// Destructor:
// --------------------------------------------------------

class_rods_ibm3D::~class_rods_ibm3D()
{
		
}



// --------------------------------------------------------
// Allocate arrays:
// --------------------------------------------------------

void class_rods_ibm3D::allocate()
{
	// allocate array memory (host):
	beadsH = (beadrod*)malloc(nBeads*sizeof(beadrod));
	rodsH = (rod*)malloc(nRods*sizeof(rod));
	StressletH =(tensor*)malloc(sizeof(tensor));
							
	// allocate array memory (device):	
	cudaMalloc((void **) &beads, nBeads*sizeof(beadrod));
	cudaMalloc((void **) &rods, nRods*sizeof(rod));
	cudaMalloc((void **) &states, nRods*sizeof(curandState));
	cudaMalloc((void **) &Stresslet, sizeof(tensor));
	if (binsFlag) {	
		// linked-list cells data	
		cudaMalloc((void **) &bins.binMembers, bins.nBins*bins.binMax*sizeof(int));
		cudaMalloc((void **) &bins.binOccupancy, bins.nBins*sizeof(int));
		cudaMalloc((void **) &bins.binMap, bins.nBins*26*sizeof(int));
		// radix-sort data
		cudaMalloc((void **) &radix.particleCellIDs, nBeads*sizeof(int));
		cudaMalloc((void **) &radix.particleIndices, nBeads*sizeof(int));
		cudaMalloc((void **) &radix.cellStart, radix.nCells*sizeof(int));
		cudaMalloc((void **) &radix.cellEnd, radix.nCells*sizeof(int));		
		cudaMalloc((void **) &radix.cellMap, radix.nCells*26*sizeof(int));
		cudaMalloc((void **) &radix.newParticleIndices, nBeads*sizeof(int));
	}	
}



// --------------------------------------------------------
// Deallocate arrays:
// --------------------------------------------------------

void class_rods_ibm3D::deallocate()
{
	// free array memory (host):
	free(beadsH);
	free(rodsH);
					
	// free array memory (device):
	cudaFree(beads);
	cudaFree(rods);
	if (binsFlag) {
		// linked-list cells data	
		cudaFree(bins.binMembers);
		cudaFree(bins.binOccupancy);
		cudaFree(bins.binMap);
		// radix-sort data
		cudaFree(radix.particleCellIDs);
		cudaFree(radix.particleIndices);
		cudaFree(radix.cellStart);
		cudaFree(radix.cellEnd);
		cudaFree(radix.cellMap);
		cudaFree(radix.newParticleIndices);
	}		
}



// --------------------------------------------------------
// Copy arrays from host to device:
// --------------------------------------------------------

void class_rods_ibm3D::memcopy_host_to_device()
{
	cudaMemcpy(beads, beadsH, sizeof(beadrod)*nBeads, cudaMemcpyHostToDevice);	
	cudaMemcpy(rods, rodsH, sizeof(rod)*nRods, cudaMemcpyHostToDevice);	
}
	


// --------------------------------------------------------
// Copy arrays from device to host:
// --------------------------------------------------------

void class_rods_ibm3D::memcopy_device_to_host()
{
	cudaMemcpy(beadsH, beads, sizeof(beadrod)*nBeads, cudaMemcpyDeviceToHost);
	cudaMemcpy(rodsH, rods, sizeof(rod)*nRods, cudaMemcpyDeviceToHost);
	cudaMemcpy(StressletH, Stresslet, sizeof(tensor), cudaMemcpyDeviceToHost);
	
	// unwrap coordinate positions:
	unwrap_bead_coordinates(); 
}











// **********************************************************************************************
// Initialization Stuff...
// **********************************************************************************************












// --------------------------------------------------------
// Create the first rod:
// --------------------------------------------------------

void class_rods_ibm3D::create_first_rod()
{
	// set up the bead information for first rod:
	for (int i=0; i<nBeadsPerRod; i++) {
		beadsH[i].r.x = 0.0 + float(i)*L0;
		beadsH[i].r.y = 0.0;
		beadsH[i].r.z = 0.0;
		beadsH[i].rm1 = beadsH[i].r;
		beadsH[i].f = make_float3(0.0f);
		beadsH[i].rodID = 0;
		beadsH[i].centerOffset = nBeadsPerRod/2 - i;
	}
	
	// calculate geometric polar moment of inertia:
	float J = 0.0;
	int centerBead = nBeadsPerRod/2;
	for (int i=0; i<nBeadsPerRod; i++) {
		float3 rrel = beadsH[i].r - beadsH[centerBead].r;
		J += length(rrel)*length(rrel);
	}
	cout << "Rod moment of inertia = " << J << endl;
	
	
	// set up indices for ALL rods:
	for (int f=0; f<nRods; f++) {
		rodsH[f].rodType = 0;
		rodsH[f].nBeads = nBeadsPerRod;
		rodsH[f].indxB0 = f*nBeadsPerRod;      // start index for beads
		rodsH[f].headBead = f*nBeadsPerRod;    // head bead (first bead)
		rodsH[f].tailBead = f*nBeadsPerRod + nBeadsPerRod - 1;  // tail bead (last bead)
		rodsH[f].centerBead = f*nBeadsPerRod + nBeadsPerRod/2;  // center-of-mass, assuming nBeadsPerRod is odd		
		rodsH[f].J = J;                                         // geometric polar moment of inertia
		rodsH[f].nResets = 0;                       
	}
}



// --------------------------------------------------------
// Setters:
// --------------------------------------------------------

void class_rods_ibm3D::set_pbcFlag(int x, int y, int z)
{
	pbcFlag.x = x; pbcFlag.y = y; pbcFlag.z = z;
}

void class_rods_ibm3D::set_rods_radii(float rad)
{
	// set radius for ALL cells:
	for (int f=0; f<nRods; f++) rodsH[f].rad = rad;
}

void class_rods_ibm3D::set_rod_radius(int rID, float rad)
{
	// set radius for ONE rod:
	rodsH[rID].rad = rad;
}

void class_rods_ibm3D::set_rods_types(int val)
{
	// set rodType for ALL rods:
	for (int r=0; r<nRods; r++) rodsH[r].rodType = val;
}

void class_rods_ibm3D::set_rod_type(int rID, int val)
{
	// set rodType for ONE rod:
	rodsH[rID].rodType = val;
}

void class_rods_ibm3D::set_aspect_ratio(float val)
{
	// set aspect ratio for ALL rods:
	for (int r=0; r<nRods; r++) rodsH[r].ar = val;
}

void class_rods_ibm3D::set_friction_coefficient_translational(float val)
{
	fricT = val;
}

void class_rods_ibm3D::set_friction_coefficient_rotational(float val)
{
	fricR = val;
}

int class_rods_ibm3D::get_max_array_size()
{
	// return the maximum array size:
	int maxSize = nBeads;
	if (binsFlag) {
		if (bins.nBins > maxSize) maxSize = bins.nBins;
	}
	return maxSize;
}



// --------------------------------------------------------
// Assign the rod ID to every bead:
// --------------------------------------------------------

void class_rods_ibm3D::assign_rodIDs_to_beads()
{
	for (int r=0; r<nRods; r++) {
		int istr = rodsH[r].indxB0;
		int iend = istr + rodsH[r].nBeads;
		for (int i=istr; i<iend; i++) beadsH[i].rodID = r;
	}
}



// --------------------------------------------------------
// Duplicate the first rod information to all rods:
// --------------------------------------------------------

void class_rods_ibm3D::duplicate_rods()
{
	if (nRods > 1) {
		for (int r=1; r<nRods; r++) {
			// skip if filam 0 is different than filam f:
			if (rodsH[0].nBeads != rodsH[r].nBeads) {
				cout << "duplicate rods error: rods have different nBeads" << endl;
				continue;
			}
			// copy bead information:
			for (int i=0; i<rodsH[0].nBeads; i++) {
				int ii = i + rodsH[r].indxB0;
				beadsH[ii].r = beadsH[i].r;
				beadsH[ii].f = beadsH[i].f;
				beadsH[ii].rm1 = beadsH[i].rm1;
				beadsH[ii].rodID = r;
				beadsH[ii].centerOffset = beadsH[i].centerOffset;
			}
		}
	}
}



// --------------------------------------------------------
// Set mobility coefficients based on rod aspect ratio:
// --------------------------------------------------------

void class_rods_ibm3D::set_mobility_coefficients(float nu, float ar, float Lrod)
{
	// ----------------------------------------------			
	// mobility coefficients.  See Luders et al. 
	// J. Chem. Phys. 159:054901 (2023) Eqs. (15-17)
	// (note: mobility = diffusivity/kT)
	// (assume fluid density = 1)
	// ----------------------------------------------
		
	float mobPar = (log(ar) - 0.207 + 0.980/ar - 0.133/(ar*ar)) / (2.0*M_PI*nu*Lrod); 
	float mobPer = (log(ar) + 0.839 + 0.185/ar + 0.233/(ar*ar)) / (4.0*M_PI*nu*Lrod);
	float mobRot = (log(ar) - 0.662 + 0.917/ar - 0.050/(ar*ar)) / (M_PI*nu*Lrod*Lrod*Lrod) * 3.0;
		
	// set mobility coefficients for ALL rods:
	for (int r=0; r<nRods; r++) {
		rodsH[r].mobPar = mobPar;
		rodsH[r].mobPer = mobPer;
		rodsH[r].mobRot = mobRot;
	}
	
	// output the numbers:
	cout << " " << endl;
	cout << "Rod aspect ratio = " << ar << endl;
	cout << "Rod mobility coeff (parallel) = " << mobPar << endl;
	cout << "Rod mobility coeff (perpendicular) = " << mobPer << endl;
	cout << "Rod mobility coeff (rotational) = " << mobRot << endl;	
}



// --------------------------------------------------------
// randomize cell positions and orientations:
// --------------------------------------------------------

void class_rods_ibm3D::randomize_rods(float sepWall)
{
	// copy bead positions from device to host:
	cudaMemcpy(beadsH, beads, sizeof(beadrod)*nBeads, cudaMemcpyDeviceToHost);
	
	// assign random position and orientation to each filament:
	for (int f=0; f<nRods; f++) {
		float3 shift = make_float3(0.0,0.0,0.0);
		// get random position
		shift.x = (float)rand()/RAND_MAX*Box.x;
		shift.y = sepWall + (float)rand()/RAND_MAX*(Box.y-2.0*sepWall);
		shift.z = sepWall + (float)rand()/RAND_MAX*(Box.z-2.0*sepWall);
		rotate_and_shift_bead_positions(f,shift.x,shift.y,shift.z);
	}
	
	// copy node positions from host to device:
	cudaMemcpy(beads, beadsH, sizeof(beadrod)*nBeads, cudaMemcpyHostToDevice);	
}



// --------------------------------------------------------
// randomize cell positions and orientations:
// --------------------------------------------------------

void class_rods_ibm3D::randomize_rods_inside_sphere(float xs, float ys, float zs, float rs, float sepWall)
{
	// copy bead positions from device to host:
	cudaMemcpy(beadsH, beads, sizeof(beadrod)*nBeads, cudaMemcpyDeviceToHost);
	
	// assign random position and orientation to each filament inside a sphere:
	float3 sphere = make_float3(xs,ys,zs);
	for (int f=0; f<nRods; f++) {
		float3 shift = make_float3(0.0,0.0,0.0);
		bool outsideSphere = true;
		while (outsideSphere) {
			// get random position
			shift.x = (float)rand()/RAND_MAX*Box.x;
			shift.y = (float)rand()/RAND_MAX*Box.y;
			shift.z = (float)rand()/RAND_MAX*Box.z;
			float r = length(shift - sphere);
			if (r <= (rs - sepWall)) outsideSphere = false;
		}
		rotate_and_shift_bead_positions(f,shift.x,shift.y,shift.z);
	}
		
	// copy node positions from host to device:
	cudaMemcpy(beads, beadsH, sizeof(beadrod)*nBeads, cudaMemcpyHostToDevice);	
}



// --------------------------------------------------------
// randomize rod positions in cylinder:
// --------------------------------------------------------

void class_rods_ibm3D::randomize_rods_cylinder()
{
	
	// copy bead positions from device to host:
	cudaMemcpy(beadsH, beads, sizeof(beadrod)*nBeads, cudaMemcpyDeviceToHost);
			
	// assign random position and orientation to each rod:
	for (int f=0; f<nRods; f++) {
		float3 shift = make_float3(0.0,0.0,0.0);
		// get random position
		float rad = (float)rand()/RAND_MAX*(chRad);
		float ang = (float)rand()/RAND_MAX*(2*M_PI);
		shift.x = (float)rand()/RAND_MAX*Box.x;		
		shift.y = rad*cos(ang) + (Box.y-1.0)/2.0;
		shift.z = rad*sin(ang) + (Box.z-1.0)/2.0;		
		rotate_and_shift_bead_positions(f,shift.x,shift.y,shift.z);
	}	
	
	// copy bead positions from host to device:
	cudaMemcpy(beads, beadsH, sizeof(beadrod)*nBeads, cudaMemcpyHostToDevice);
		
}



// --------------------------------------------------------
// randomize rod positions in duct:
// --------------------------------------------------------

void class_rods_ibm3D::randomize_rods_duct()
{
	
	// copy bead positions from device to host:
	cudaMemcpy(beadsH, beads, sizeof(beadrod)*nBeads, cudaMemcpyDeviceToHost);
			
	// assign random position and orientation to each rod:
	for (int f=0; f<nRods; f++) {
		float3 shift = make_float3(0.0,0.0,0.0);
		// get random position
		float rad = (float)rand()/RAND_MAX*(chRad);
		float ang = (float)rand()/RAND_MAX*(2*M_PI);
		shift.x = (float)rand()/RAND_MAX*Box.x;		
		shift.y = (float)rand()/RAND_MAX*Box.y;
		shift.z = (float)rand()/RAND_MAX*Box.z;		
		rotate_and_shift_bead_positions(f,shift.x,shift.y,shift.z);
	}	
	
	// copy bead positions from host to device:
	cudaMemcpy(beads, beadsH, sizeof(beadrod)*nBeads, cudaMemcpyHostToDevice);
		
}



// --------------------------------------------------------
// randomize rod positions in nozzle:
// --------------------------------------------------------

void class_rods_ibm3D::randomize_rods_nozzle(float lenCylinder, float radInlet, float radOutlet, float Lrod)
{
	// copy bead positions from device to host:
	cudaMemcpy(beadsH, beads, sizeof(beadrod)*nBeads, cudaMemcpyDeviceToHost);
			
	// assign random position and orientation to each rod:
	for (int f=0; f<nRods; f++) {
		
		float3 shift = make_float3(0.0,0.0,0.0);
		
		// get random x-position, but scale the probability of accepting that
		// position by the ratio of the local radius to the inlet radius
		float xpos,chRadLocal,randNum;
		do {
			xpos = 0.55*Lrod + (float)rand()/RAND_MAX*(Box.x-2.0*Lrod);
			if (xpos <= lenCylinder) chRadLocal = radInlet;
			if (xpos >  lenCylinder) chRadLocal = radInlet + (radOutlet - radInlet)*(xpos-lenCylinder)/(Box.x-lenCylinder);
			randNum = (float)rand()/RAND_MAX;
		} while (randNum > chRadLocal/radInlet);
		
		// once accepted, proceed to calculate radial position:	
		float rad = (float)rand()/RAND_MAX*(chRadLocal);
		float ang = (float)rand()/RAND_MAX*(2*M_PI);		
		shift.x = xpos;
		shift.y = rad*cos(ang) + (Box.y-1.0)/2.0;
		shift.z = rad*sin(ang) + (Box.z-1.0)/2.0;
		rotate_and_shift_bead_positions(f,shift.x,shift.y,shift.z);
	}	
	
	// copy bead positions from host to device:
	cudaMemcpy(beads, beadsH, sizeof(beadrod)*nBeads, cudaMemcpyHostToDevice);	
}



// --------------------------------------------------------
// randomize rod positions for nozzle, but place rods
// in the cylinder and backfill zones only:
// --------------------------------------------------------

void class_rods_ibm3D::randomize_rods_nozzle_backfill(float lenCylinder, float radInlet, float radOutlet, float Lrod)
{
	// copy bead positions from device to host:
	cudaMemcpy(beadsH, beads, sizeof(beadrod)*nBeads, cudaMemcpyDeviceToHost);
	
	// find length of backfill zone such that volume of backfill zone is equal to volume of nozzle zone:
	float Vnozzle = M_PI*(Box.x-lenCylinder)*(radInlet*radInlet + radOutlet*radOutlet + radInlet*radOutlet)/3.0;	
	float lenBackfill = Vnozzle/(M_PI*radInlet*radInlet);
	float offset = Lrod/2.0 + 1.0;   // rod half-length plus a little

	// loop over rods:
	for (int i=0; i<nRods; i++) {
		
		// find new rod position & orientation in loading zone or backfill zone:
		while (true) {
			
			// get random position in loading zone:
			float ran1 = (float)rand()/RAND_MAX;
			float ran2 = (float)rand()/RAND_MAX;
			float ran3 = (float)rand()/RAND_MAX;
			float lenRange = lenBackfill + lenCylinder;
			float xpo = -lenBackfill + offset + ran1*(lenRange - 2.0*offset);
			float rad = ran2*(radInlet);
			float ang = ran3*(2*M_PI);
			rodsH[i].r.x = xpo;
			rodsH[i].r.y = rad*cos(ang) + (Box.y-1.0)/2.0;
			rodsH[i].r.z = rad*sin(ang) + (Box.z-1.0)/2.0;
		
			// get random orientation:
			float ran4 = (float)rand()/RAND_MAX;
			float ran5 = (float)rand()/RAND_MAX;
			float phi = ran4*(2*M_PI);  // azimuthal angle
			float psi = 2.0*ran5 - 1.0; // random num from -1 to 1
			rodsH[i].p.x = sqrt(1.0-psi*psi)*cos(phi);
			rodsH[i].p.y = sqrt(1.0-psi*psi)*sin(phi);
			rodsH[i].p.z = psi;
				
			// radial position of rod head:
			float3 head = rodsH[i].r + offset*rodsH[i].p;		
			float ymid = (Box.y-1.0)/2.0;
			float zmid = (Box.z-1.0)/2.0;
			float hyi = head.y - ymid;  // distance to channel centerline
			float hzi = head.z - zmid;  // "                            "
			float hri = sqrt(hyi*hyi + hzi*hzi);
					
			// radial position of rod tail:
			float3 tail = rodsH[i].r - offset*rodsH[i].p;			
			float tyi = tail.y - ymid;  // distance to channel centerline
			float tzi = tail.z - zmid;  // "                            "
			float tri = sqrt(tyi*tyi + tzi*tzi);
			
			// if head and tail are inside the radial wall, then accept and exit:
			if (hri < (radInlet-0.5) && tri < (radInlet-0.5)) {
				rotate_and_shift_bead_positions_using_orientation_vector(i);
				break;
			}
			
		}		
	}
		
	// copy bead positions from host to device:
	cudaMemcpy(beads, beadsH, sizeof(beadrod)*nBeads, cudaMemcpyHostToDevice);	
}



// --------------------------------------------------------
// randomize rod positions, but all oriented in x-dir:
// --------------------------------------------------------

void class_rods_ibm3D::randomize_rods_xdir_alligned_cylinder(float L, float R, float sepWall, float sepMin)
{
	// copy bead positions from device to host:
	cudaMemcpy(beadsH, beads, sizeof(beadrod)*nBeads, cudaMemcpyDeviceToHost);
		
	// assign random position and orientation to each rod:
	float3* rodCOM = (float3*)malloc(nRods*sizeof(float3));
	for (int r=0; r<nRods; r++) {
		rodCOM[r] = make_float3(0.0);
		float3 shift = make_float3(0.0,0.0,0.0);	
		bool tooClose = true;
		while (tooClose) {
			// reset tooClose to false
			tooClose = false;
			// get random position
			float rad = (float)rand()/RAND_MAX*(chRad - sepWall);
			float ang = (float)rand()/RAND_MAX*(2*M_PI);
			shift.x = (float)rand()/RAND_MAX*Box.x;		
			shift.y = rad*cos(ang) + (Box.y-1.0)/2.0;
			shift.z = rad*sin(ang) + (Box.z-1.0)/2.0;		
			// check with other cells
			for (int d=0; d<r; d++) {
				if (cylinder_overlap(shift,rodCOM[d],L,R,sepMin)) {                    
					tooClose = true;
                    break;
				}				
			}			
		}
		rodCOM[r] = shift;	
		shift_bead_positions(r,shift.x,shift.y,shift.z);
	}
		
	// copy bead positions from host to device:
	cudaMemcpy(beads, beadsH, sizeof(beadrod)*nBeads, cudaMemcpyHostToDevice);	
}



// --------------------------------------------------------
// randomize rod positions, but all oriented
// in x-direction inside a cylindrical channel.  Here,
// rods are put in groups with the same
// x-position and random radial positions.
// --------------------------------------------------------

void class_rods_ibm3D::semi_randomize_rods_xdir_alligned_cylinder(float L, float R, float sepWall, float sepMin)
{
	// copy bead positions from device to host:
	cudaMemcpy(beadsH, beads, sizeof(beadrod)*nBeads, cudaMemcpyDeviceToHost);
	
	// calculate 'group' parameters:
	int nGroups = int(Box.x/(L+sepMin));
	int nRods_per_group = nRods/nGroups;
	if (nRods%nGroups > 0) nRods_per_group += 1;  // in case nRods/nGroups is not a round number
	float groupLength = Box.x/float(nGroups);
	
	cout << "number of groups = " << nGroups << endl;
	cout << "number of rods per group = " << nRods_per_group << endl;
	cout << "group length = " << groupLength << endl;
	
	// arrays needed for positioning rods:
	float3* rodCOM = (float3*)malloc(nRods*sizeof(float3));
	int* rodGroup = (int*)malloc(nRods*sizeof(int));
	
	// assign random position and orientation to each rod:
	for (int r=0; r<nRods; r++) {
		rodCOM[r] = make_float3(0.0);
		rodGroup[r] = r/nRods_per_group;
		float3 shift = make_float3(0.0,0.0,0.0);	
		bool tooClose = true;
		while (tooClose) {
			// reset tooClose to false
			tooClose = false;
			// get random position
			float rad = (float)rand()/RAND_MAX*(chRad - sepWall);
			float ang = (float)rand()/RAND_MAX*(2*M_PI);
			shift.x = groupLength/2.0 + rodGroup[r]*groupLength;
			
			if (shift.x > Box.x) cout << shift.x << " " << rodGroup[r] << endl;
			
			shift.y = rad*cos(ang) + (Box.y-1.0)/2.0;
			shift.z = rad*sin(ang) + (Box.z-1.0)/2.0;		
			// check with other rods
			for (int d=0; d<r; d++) {
				// only check overlap for rods in the same group
				if (rodGroup[d] != rodGroup[r]) continue;
				if (cylinder_overlap(shift,rodCOM[d],L,R,sepMin)) {                    
					tooClose = true;
                    break;
				}				
			}			
		}
		rodCOM[r] = shift;	
		shift_bead_positions(r,shift.x,shift.y,shift.z);
	}
	
	// copy bead positions from host to device:
	cudaMemcpy(beads, beadsH, sizeof(beadrod)*nBeads, cudaMemcpyHostToDevice);
}



// --------------------------------------------------------
// calculate separation distance using PBCs:
// --------------------------------------------------------

float class_rods_ibm3D::calc_separation_pbc(float3 r1, float3 r2)
{
	float3 dr = r1 - r2;
	dr -= roundf(dr/Box)*Box;
	return length(dr);
}



// --------------------------------------------------------
// Shift IBM start positions by specified amount:
// --------------------------------------------------------

void class_rods_ibm3D::shift_bead_positions(int fID, float xsh, float ysh, float zsh)
{
	int istr = rodsH[fID].indxB0;
	int iend = istr + rodsH[fID].nBeads;
	for (int i=istr; i<iend; i++) {
		beadsH[i].r.x += xsh;
		beadsH[i].r.y += ysh;
		beadsH[i].r.z += zsh;
		beadsH[i].rm1 = beadsH[i].r;
	}
}



// --------------------------------------------------------
// Shift IBM start positions by specified amount:
// --------------------------------------------------------

void class_rods_ibm3D::rotate_and_shift_bead_positions(int fID, float xsh, float ysh, float zsh)
{
	// random rotation angles:
	float a = 2.0*M_PI*((float)rand()/RAND_MAX - 0.5);  // alpha
	float b = 2.0*M_PI*((float)rand()/RAND_MAX - 0.5);  // beta
	float g = 2.0*M_PI*((float)rand()/RAND_MAX - 0.5);  // gamma
	
	// update node positions:
	int istr = rodsH[fID].indxB0;
	int iend = istr + rodsH[fID].nBeads;
	
	for (int i=istr; i<iend; i++) {
		// rotate:
		float xrot = beadsH[i].r.x*(cos(a)*cos(b)) + beadsH[i].r.y*(cos(a)*sin(b)*sin(g)-sin(a)*cos(g)) + beadsH[i].r.z*(cos(a)*sin(b)*cos(g)+sin(a)*sin(g));
		float yrot = beadsH[i].r.x*(sin(a)*cos(b)) + beadsH[i].r.y*(sin(a)*sin(b)*sin(g)+cos(a)*cos(g)) + beadsH[i].r.z*(sin(a)*sin(b)*cos(g)-cos(a)*sin(g));
		float zrot = beadsH[i].r.x*(-sin(b))       + beadsH[i].r.y*(cos(b)*sin(g))                      + beadsH[i].r.z*(cos(b)*cos(g));
		// shift:		 
		beadsH[i].r.x = xrot + xsh;
		beadsH[i].r.y = yrot + ysh;
		beadsH[i].r.z = zrot + zsh;
		beadsH[i].rm1 = beadsH[i].r;		
	}
}



// --------------------------------------------------------
// Shift IBM start positions by specified amount:
// --------------------------------------------------------

void class_rods_ibm3D::rotate_and_shift_bead_positions(int fID, float xsh, float ysh, float zsh, float a, float b, float g)
{
	// update node positions:
	int istr = rodsH[fID].indxB0;
	int iend = istr + rodsH[fID].nBeads;
	
	for (int i=istr; i<iend; i++) {
		// rotate:
		float xrot = beadsH[i].r.x*(cos(a)*cos(b)) + beadsH[i].r.y*(cos(a)*sin(b)*sin(g)-sin(a)*cos(g)) + beadsH[i].r.z*(cos(a)*sin(b)*cos(g)+sin(a)*sin(g));
		float yrot = beadsH[i].r.x*(sin(a)*cos(b)) + beadsH[i].r.y*(sin(a)*sin(b)*sin(g)+cos(a)*cos(g)) + beadsH[i].r.z*(sin(a)*sin(b)*cos(g)-cos(a)*sin(g));
		float zrot = beadsH[i].r.x*(-sin(b))       + beadsH[i].r.y*(cos(b)*sin(g))                      + beadsH[i].r.z*(cos(b)*cos(g));
		// shift:		 
		beadsH[i].r.x = xrot + xsh;
		beadsH[i].r.y = yrot + ysh;
		beadsH[i].r.z = zrot + zsh;
		beadsH[i].rm1 = beadsH[i].r;
	}
}



// --------------------------------------------------------
// Shift IBM start positions by specified amount:
// --------------------------------------------------------

void class_rods_ibm3D::rotate_and_shift_bead_positions_using_orientation_vector(int fID)
{
	// update node positions:
	int istr = rodsH[fID].indxB0;
	int iend = istr + rodsH[fID].nBeads;
	
	for (int i=istr; i<iend; i++) {
		float offset = float(rodsH[fID].centerBead - i);
		beadsH[i].r = rodsH[fID].r + L0*offset*rodsH[fID].p;
	}
}



// --------------------------------------------------------
// Calculate wall forces:
// --------------------------------------------------------

void class_rods_ibm3D::compute_wall_forces(int nBlocks, int nThreads)
{
	if (pbcFlag.y==0 && pbcFlag.z==1) wall_forces_ydir(nBlocks,nThreads);
	if (pbcFlag.y==1 && pbcFlag.z==0) wall_forces_zdir(nBlocks,nThreads);
	if (pbcFlag.y==0 && pbcFlag.z==0) wall_forces_ydir_zdir(nBlocks,nThreads);
} 



// --------------------------------------------------------
// Take step forward for rods IBM:
// --------------------------------------------------------

void class_rods_ibm3D::stepIBM_Euler(class_scsp_D3Q19& lbm, int nBlocks, int nThreads) 
{
		
	// ----------------------------------------------------------
	//  here, the Euler algorithm is used to update the 
	//  rod positions 
	// ----------------------------------------------------------
	
	// zero fluid forces:
	lbm.zero_forces(nBlocks,nThreads);
	
	
	// LOOP over the below code for IBM sub-steps...
	
	
	// re-build bin lists for rod beads:
	if (nRods > 1) {
		reset_bin_lists(nBlocks,nThreads);
		build_bin_lists(nBlocks,nThreads);
	}
		
	// calculate IBM forces:
	//zero_stresslet(nBlocks,nThreads);
	zero_bead_forces(nBlocks,nThreads);
	zero_rod_forces_torques_moments(nBlocks,nThreads);
	lbm.interpolate_gradient_of_velocity_rod(nBlocks,nThreads,beads,nBeads);
	if (nRods > 1) nonbonded_bead_interactions(nBlocks,nThreads);
	//if (nRods > 1) nonbonded_bead_interactions_with_virial(nBlocks,nThreads);	
	compute_wall_forces(nBlocks,nThreads);	
	unwrap_bead_coordinates(nBlocks,nThreads);
	sum_rod_forces_torques_moments(nBlocks,nThreads);
	//sum_bead_rod_stresslet(nBlocks,nThreads);	
			
	// update IBM positions:
	enforce_max_rod_force_torque(nBlocks,nThreads);
	update_rod_position_orientation_fluid(nBlocks,nThreads);
	update_bead_position_rods(nBlocks,nThreads);
	update_bead_velocity_rods(nBlocks,nThreads);
	
	// extrapolate rod force to fluid lattice (this uses bead positions from before update):
	lbm.extrapolate_force_bead_rod(nBlocks,nThreads,beads,rods,Box,pbcFlag,L0,nBeads,nBeadsPerRod);

}



// --------------------------------------------------------
// Take step forward for rods IBM:
// --------------------------------------------------------

void class_rods_ibm3D::stepIBM_Euler_radix(class_scsp_D3Q19& lbm, int nBlocks, int nThreads) 
{
	
	// ----------------------------------------------------------
	//  here, the Euler algorithm is used to update the 
	//  rod positions 
	// ----------------------------------------------------------
	
	// zero fluid forces:
	lbm.zero_forces(nBlocks,nThreads);
	
	// calculate IBM forces:
	zero_bead_forces(nBlocks,nThreads);
	zero_rod_forces_torques_moments(nBlocks,nThreads);
	lbm.interpolate_gradient_of_velocity_rod(nBlocks,nThreads,beads,nBeads);
	radix_nonbonded_bead_interactions_with_friction(nBlocks,nThreads);
	compute_wall_forces(nBlocks,nThreads);
	unwrap_bead_coordinates(nBlocks,nThreads);
	sum_rod_forces_torques_moments(nBlocks,nThreads);	
	
	// update IBM positions:
	enforce_max_rod_force_torque(nBlocks,nThreads);
	update_rod_position_orientation_fluid(nBlocks,nThreads);
	update_bead_position_rods(nBlocks,nThreads);
	update_bead_velocity_rods(nBlocks,nThreads);
	
	// extrapolate rod force to fluid lattice (this uses bead positions from before update):
	lbm.extrapolate_force_bead_rod(nBlocks,nThreads,beads,rods,Box,pbcFlag,L0,nBeads,nBeadsPerRod);
	
}



// --------------------------------------------------------
// Take step forward for rods IBM:
// --------------------------------------------------------

void class_rods_ibm3D::stepIBM_Euler_kolmogorov(class_scsp_D3Q19& lbm, int nBlocks, int nThreads) 
{
		
	// ----------------------------------------------------------
	//  here, the Euler algorithm is used to update the 
	//  rod positions 
	// ----------------------------------------------------------
	
	// zero fluid forces:
	lbm.zero_forces(nBlocks,nThreads);
	
	
	// LOOP over the below code for IBM sub-steps...
	
	
	// re-build bin lists for rod beads:
	if (nRods > 1) {
		reset_bin_lists(nBlocks,nThreads);
		build_bin_lists(nBlocks,nThreads);
	}
		
	// calculate IBM forces:
	zero_bead_forces(nBlocks,nThreads);
	zero_rod_forces_torques_moments(nBlocks,nThreads);
	lbm.interpolate_gradient_of_velocity_rod(nBlocks,nThreads,beads,nBeads);
	if (nRods > 1) nonbonded_bead_interactions(nBlocks,nThreads);
	unwrap_bead_coordinates(nBlocks,nThreads);
	sum_rod_forces_torques_moments(nBlocks,nThreads);
			
	// update IBM positions:
	enforce_max_rod_force_torque(nBlocks,nThreads);
	update_rod_position_orientation_fluid(nBlocks,nThreads);
	update_bead_position_rods(nBlocks,nThreads);
	update_bead_velocity_rods(nBlocks,nThreads);
	
	// extrapolate rod force to fluid lattice (this uses bead positions from before update):
	lbm.extrapolate_force_bead_rod(nBlocks,nThreads,beads,rods,Box,pbcFlag,L0,nBeads,nBeadsPerRod);

}



// --------------------------------------------------------
// Take step forward for rods IBM:
// --------------------------------------------------------

void class_rods_ibm3D::stepIBM_Euler_settling(class_scsp_D3Q19& lbm, float Fzgrav, int nBlocks, int nThreads) 
{
		
	// ----------------------------------------------------------
	//  here, the Euler algorithm is used to update the 
	//  rod positions 
	// ----------------------------------------------------------
	
	// zero fluid forces:
	lbm.zero_forces(nBlocks,nThreads);
	
	
	// LOOP over the below code for IBM sub-steps...
	
	
	// re-build bin lists for rod beads:
	if (nRods > 1) {
		reset_bin_lists(nBlocks,nThreads);
		build_bin_lists(nBlocks,nThreads);
	}
		
	// calculate IBM forces:
	zero_bead_forces(nBlocks,nThreads);
	zero_rod_forces_torques_moments(nBlocks,nThreads);
	lbm.interpolate_gradient_of_velocity_rod(nBlocks,nThreads,beads,nBeads);
	if (nRods > 1) nonbonded_bead_interactions(nBlocks,nThreads);
	compute_wall_forces(nBlocks,nThreads);	
	add_gravity_force_to_beads(Fzgrav,nBlocks,nThreads);
	unwrap_bead_coordinates(nBlocks,nThreads);
	sum_rod_forces_torques_moments(nBlocks,nThreads);
			
	// update IBM positions:
	enforce_max_rod_force_torque(nBlocks,nThreads);
	update_rod_position_orientation_fluid(nBlocks,nThreads);
	update_bead_position_rods(nBlocks,nThreads);
	update_bead_velocity_rods(nBlocks,nThreads);
	
	// extrapolate rod force to fluid lattice (this uses bead positions from before update):
	lbm.extrapolate_force_bead_rod(nBlocks,nThreads,beads,rods,Box,pbcFlag,L0,nBeads,nBeadsPerRod);

}



// --------------------------------------------------------
// Take step forward for rods IBM:
// --------------------------------------------------------

void class_rods_ibm3D::stepIBM_Euler_cylindrical_channel(class_scsp_D3Q19& lbm, float chRad, int nBlocks, int nThreads) 
{
		
	// ----------------------------------------------------------
	//  here, the Euler algorithm is used to update the 
	//  rod positions 
	// ----------------------------------------------------------
	
	// zero fluid forces:
	lbm.zero_forces(nBlocks,nThreads);
	
	
	// LOOP over the below code for IBM sub-steps...	
	
	
	
	// re-build bin lists for rod beads:
	if (nRods > 1) {
		reset_bin_lists(nBlocks,nThreads);
		build_bin_lists(nBlocks,nThreads);
	}	
	
	// calculate IBM forces:
	zero_bead_forces(nBlocks,nThreads);
	zero_rod_forces_torques_moments(nBlocks,nThreads);
	lbm.interpolate_gradient_of_velocity_rod(nBlocks,nThreads,beads,nBeads);
	if (nRods > 1) nonbonded_bead_interactions(nBlocks,nThreads); 
	compute_wall_forces_cylinder(chRad,nBlocks,nThreads);	
	unwrap_bead_coordinates(nBlocks,nThreads);
	sum_rod_forces_torques_moments(nBlocks,nThreads);	
	
	// update IBM positions:
	enforce_max_rod_force_torque(nBlocks,nThreads);
	update_rod_position_orientation_fluid(nBlocks,nThreads);
	update_bead_position_rods(nBlocks,nThreads);
	update_bead_velocity_rods(nBlocks,nThreads);
	
	// extrapolate rod force to fluid lattice (this uses bead positions from before update):
	lbm.extrapolate_force_bead_rod(nBlocks,nThreads,beads,rods,Box,pbcFlag,L0,nBeads,nBeadsPerRod);	
			
}



// --------------------------------------------------------
// Take step forward for rods IBM:
// --------------------------------------------------------

void class_rods_ibm3D::stepIBM_Euler_nozzle_channel(class_scsp_D3Q19& lbm, float lenCylinder, 
                                                    float lenInlet, float radInlet, float radOutlet,
													float backfillVel, int nBlocks, int nThreads) 
{
		
	// ----------------------------------------------------------
	//  here, the Euler algorithm is used to update the 
	//  rod positions 
	// ----------------------------------------------------------
	
	// zero fluid forces:
	lbm.zero_forces(nBlocks,nThreads);
	//lbm.hydrodynamic_force_bead_rod(nBlocks,nThreads,beads,nBeads,nBeadsPerRod); 	
	
	
	
	// LOOP over the below code for IBM sub-steps...	
	
	
	
	// re-build bin lists for rod beads:
	if (nRods > 1) {
		reset_bin_lists(nBlocks,nThreads);
		build_bin_lists(nBlocks,nThreads);
	}
		
	// calculate IBM forces:
	zero_bead_forces(nBlocks,nThreads);
	zero_rod_forces_torques_moments(nBlocks,nThreads);
	lbm.interpolate_gradient_of_velocity_rod(nBlocks,nThreads,beads,nBeads);
	if (nRods > 1) nonbonded_bead_interactions_with_friction(nBlocks,nThreads);
	check_if_rod_contacting_nozzle(lenCylinder,radInlet,radOutlet,nBlocks,nThreads);
	compute_wall_forces_nozzle(lenCylinder,radInlet,radOutlet,nBlocks,nThreads);	
	unwrap_bead_coordinates(nBlocks,nThreads);
	sum_rod_forces_torques_moments(nBlocks,nThreads);	
	
	// update IBM positions:
	enforce_max_rod_force_torque(nBlocks,nThreads);
	assign_velocity_to_backfill_rods(backfillVel,nBlocks,nThreads);
	update_rod_position_orientation_fluid(nBlocks,nThreads);
	move_rod_back_to_inlet_random(lenInlet,radInlet,radOutlet,nBlocks,nThreads);
	update_bead_position_rods(nBlocks,nThreads);
	update_bead_velocity_rods(nBlocks,nThreads);
	
	// extrapolate rod force to fluid lattice (this uses bead positions from before update):
	lbm.extrapolate_force_bead_rod(nBlocks,nThreads,beads,rods,Box,pbcFlag,L0,nBeads,nBeadsPerRod);
			
}



// --------------------------------------------------------
// Take step forward for rods IBM:
// --------------------------------------------------------

void class_rods_ibm3D::stepIBM_Euler_nozzle_channel_radix(class_scsp_D3Q19& lbm, float lenCylinder, 
                                                          float lenInlet, float radInlet, float radOutlet,
													      float backfillVel, int nBlocks, int nThreads) 
{
		
	// ----------------------------------------------------------
	//  here, the Euler algorithm is used to update the 
	//  rod positions 
	// ----------------------------------------------------------
	
	// zero fluid forces:
	lbm.zero_forces(nBlocks,nThreads);
	
	// calculate IBM forces:
	zero_bead_forces(nBlocks,nThreads);
	zero_rod_forces_torques_moments(nBlocks,nThreads);
	lbm.interpolate_gradient_of_velocity_rod(nBlocks,nThreads,beads,nBeads);
	radix_nonbonded_bead_interactions_with_friction(nBlocks,nThreads);
	check_if_rod_contacting_nozzle(lenCylinder,radInlet,radOutlet,nBlocks,nThreads);
	compute_wall_forces_nozzle(lenCylinder,radInlet,radOutlet,nBlocks,nThreads);	
	unwrap_bead_coordinates(nBlocks,nThreads);
	sum_rod_forces_torques_moments(nBlocks,nThreads);	
	
	// update IBM positions:
	enforce_max_rod_force_torque(nBlocks,nThreads);
	assign_velocity_to_backfill_rods(backfillVel,nBlocks,nThreads);
	update_rod_position_orientation_fluid(nBlocks,nThreads);
	move_rod_back_to_inlet_random(lenInlet,radInlet,radOutlet,nBlocks,nThreads);
	update_bead_position_rods(nBlocks,nThreads);
	update_bead_velocity_rods(nBlocks,nThreads);
	
	// extrapolate rod force to fluid lattice (this uses bead positions from before update):
	lbm.extrapolate_force_bead_rod(nBlocks,nThreads,beads,rods,Box,pbcFlag,L0,nBeads,nBeadsPerRod);
			
}



// --------------------------------------------------------
// Take step forward for rods IBM (only pushing into
// cylindrical channel):
// --------------------------------------------------------

void class_rods_ibm3D::stepIBM_Euler_push_inside_cylinder(int nSteps, float chRad, int nBlocks, int nThreads) 
{
		
	// ----------------------------------------------------------
	//  Here, the objective is to push rods inside a cylindrical 
	//  channel.  The Euler algorithm is used to update the 
	//  rod positions, but no fluid is considered and no inter-rod
	//  interactions are included.  
	// ----------------------------------------------------------
	
	cout << " " << endl;
	cout << "Pushing rods inside cylinder..." << endl;
	cout << " " << endl;
	
	for (int i=0; i<nSteps; i++) {
		// calculate IBM forces:
		zero_bead_forces(nBlocks,nThreads);
		zero_rod_forces_torques_moments(nBlocks,nThreads);
		push_rods_inside_cylinder(chRad,nBlocks,nThreads);	
		sum_rod_forces_torques_moments(nBlocks,nThreads);	
	
		// update IBM positions:
		enforce_max_rod_force_torque(nBlocks,nThreads);
		update_rod_position_orientation_no_fluid(nBlocks,nThreads);
		update_bead_position_rods(nBlocks,nThreads);
	}
	
	cudaDeviceSynchronize(); 
				
}



// --------------------------------------------------------
// Take step forward for rods IBM (only pushing into
// rectangular duct):
// --------------------------------------------------------

void class_rods_ibm3D::stepIBM_Euler_push_inside_duct(int nSteps, int nBlocks, int nThreads) 
{
		
	// ----------------------------------------------------------
	//  Here, the objective is to push rods inside a cylindrical 
	//  channel.  The Euler algorithm is used to update the 
	//  rod positions, but no fluid is considered and no inter-rod
	//  interactions are included.  
	// ----------------------------------------------------------
	
	cout << " " << endl;
	cout << "Pushing rods inside duct..." << endl;
	cout << " " << endl;
	
	for (int i=0; i<nSteps; i++) {
		// calculate IBM forces:
		zero_bead_forces(nBlocks,nThreads);
		zero_rod_forces_torques_moments(nBlocks,nThreads);
		push_rods_inside_duct(nBlocks,nThreads);	
		sum_rod_forces_torques_moments(nBlocks,nThreads);	
	
		// update IBM positions:
		enforce_max_rod_force_torque(nBlocks,nThreads);
		update_rod_position_orientation_no_fluid(nBlocks,nThreads);
		update_bead_position_rods(nBlocks,nThreads);
	}
	
	cudaDeviceSynchronize(); 
				
}



// --------------------------------------------------------
// Take step forward for rods IBM (only pushing into
// rectangular duct):
// --------------------------------------------------------

void class_rods_ibm3D::stepIBM_Euler_push_inside_slit(int nSteps, int nBlocks, int nThreads) 
{
		
	// ----------------------------------------------------------
	//  Here, the objective is to push rods inside a cylindrical 
	//  channel.  The Euler algorithm is used to update the 
	//  rod positions, but no fluid is considered and no inter-rod
	//  interactions are included.  
	// ----------------------------------------------------------
	
	cout << " " << endl;
	cout << "Pushing rods inside slit..." << endl;
	cout << " " << endl;
	
	for (int i=0; i<nSteps; i++) {
		// calculate IBM forces:
		zero_bead_forces(nBlocks,nThreads);
		zero_rod_forces_torques_moments(nBlocks,nThreads);
		push_rods_inside_slit(nBlocks,nThreads);	
		sum_rod_forces_torques_moments(nBlocks,nThreads);	
	
		// update IBM positions:
		enforce_max_rod_force_torque(nBlocks,nThreads);
		update_rod_position_orientation_no_fluid(nBlocks,nThreads);
		update_bead_position_rods(nBlocks,nThreads);
	}
	
	cudaDeviceSynchronize(); 
				
}



// --------------------------------------------------------
// Take step forward for rods IBM (only pushing into
// cylindrical channel):
// --------------------------------------------------------

void class_rods_ibm3D::stepIBM_Euler_push_inside_nozzle(int nSteps, float lenCylinder, float radInlet, float radOutlet, int nBlocks, int nThreads) 
{
		
	// ----------------------------------------------------------
	//  Here, the objective is to push rods inside a cylindrical 
	//  channel.  The Euler algorithm is used to update the 
	//  rod positions, but no fluid is considered and no inter-rod
	//  interactions are included.  
	// ----------------------------------------------------------
	
	cout << " " << endl;
	cout << "Pushing rods inside nozzle..." << endl;
	cout << " " << endl;
	
	for (int i=0; i<nSteps; i++) {
		// calculate IBM forces:
		zero_bead_forces(nBlocks,nThreads);
		zero_rod_forces_torques_moments(nBlocks,nThreads);
		push_rods_inside_nozzle(lenCylinder,radInlet,radOutlet,nBlocks,nThreads);	
		sum_rod_forces_torques_moments(nBlocks,nThreads);	
	
		// update IBM positions:
		enforce_max_rod_force_torque(nBlocks,nThreads);
		update_rod_position_orientation_no_fluid(nBlocks,nThreads);
		update_bead_position_rods(nBlocks,nThreads);
	}
	
	cudaDeviceSynchronize(); 
				
}



// --------------------------------------------------------
// Take step forward for rods IBM (only relaxing inside
// cylindrical channel):
// --------------------------------------------------------

void class_rods_ibm3D::stepIBM_Euler_relax_rods_in_cylinder(int nSteps, float chRad, int nBlocks, int nThreads) 
{
		
	// ----------------------------------------------------------
	//  The Euler algorithm is used to update the 
	//  rod positions, but no fluid is considered.  
	// ----------------------------------------------------------
	
	cout << " " << endl;
	cout << "Relaxing rods to eliminate overlap..." << endl;
	cout << " " << endl;
	
	for (int i=0; i<nSteps; i++) {
		// re-build bin lists for rod beads:
		if (nRods > 1) {
			reset_bin_lists(nBlocks,nThreads);
			build_bin_lists(nBlocks,nThreads);
		}		
	
		// calculate IBM forces:
		zero_bead_forces(nBlocks,nThreads);
		zero_rod_forces_torques_moments(nBlocks,nThreads);
		if (nRods > 1) nonbonded_bead_interactions(nBlocks,nThreads); 
		push_rods_inside_cylinder(chRad,nBlocks,nThreads);	
		unwrap_bead_coordinates(nBlocks,nThreads);
		sum_rod_forces_torques_moments(nBlocks,nThreads);	
	
		// update IBM positions:
		enforce_max_rod_force_torque(nBlocks,nThreads);
		update_rod_position_orientation_no_fluid(nBlocks,nThreads);
		update_bead_position_rods(nBlocks,nThreads);
	}	
	
	cudaDeviceSynchronize();
				
}



// --------------------------------------------------------
// Take step forward for rods IBM (only relaxing inside
// rectangular duct):
// --------------------------------------------------------

void class_rods_ibm3D::stepIBM_Euler_relax_rods_in_duct(int nSteps, int nBlocks, int nThreads) 
{
		
	// ----------------------------------------------------------
	//  The Euler algorithm is used to update the 
	//  rod positions, but no fluid is considered.  
	// ----------------------------------------------------------
	
	cout << " " << endl;
	cout << "Relaxing rods to eliminate overlap..." << endl;
	cout << " " << endl;
	
	for (int i=0; i<nSteps; i++) {
		// re-build bin lists for rod beads:
		if (nRods > 1) {
			reset_bin_lists(nBlocks,nThreads);
			build_bin_lists(nBlocks,nThreads);
		}		
	
		// calculate IBM forces:
		zero_bead_forces(nBlocks,nThreads);
		zero_rod_forces_torques_moments(nBlocks,nThreads);
		if (nRods > 1) nonbonded_bead_interactions(nBlocks,nThreads); 
		push_rods_inside_duct(nBlocks,nThreads);
		unwrap_bead_coordinates(nBlocks,nThreads);
		sum_rod_forces_torques_moments(nBlocks,nThreads);	
	
		// update IBM positions:
		enforce_max_rod_force_torque(nBlocks,nThreads);
		update_rod_position_orientation_no_fluid(nBlocks,nThreads);
		update_bead_position_rods(nBlocks,nThreads);
	}	
	
	cudaDeviceSynchronize();
				
}



// --------------------------------------------------------
// Take step forward for rods IBM (only relaxing inside
// rectangular duct):
// --------------------------------------------------------

void class_rods_ibm3D::stepIBM_Euler_relax_rods_in_slit(int nSteps, int nBlocks, int nThreads) 
{
		
	// ----------------------------------------------------------
	//  The Euler algorithm is used to update the 
	//  rod positions, but no fluid is considered.  
	// ----------------------------------------------------------
	
	cout << " " << endl;
	cout << "Relaxing rods to eliminate overlap..." << endl;
	cout << " " << endl;
	
	for (int i=0; i<nSteps; i++) {
		// re-build bin lists for rod beads:
		if (nRods > 1) {
			reset_bin_lists(nBlocks,nThreads);
			build_bin_lists(nBlocks,nThreads);
		}		
	
		// calculate IBM forces:
		zero_bead_forces(nBlocks,nThreads);
		zero_rod_forces_torques_moments(nBlocks,nThreads);
		if (nRods > 1) nonbonded_bead_interactions(nBlocks,nThreads); 
		push_rods_inside_slit(nBlocks,nThreads);
		unwrap_bead_coordinates(nBlocks,nThreads);
		sum_rod_forces_torques_moments(nBlocks,nThreads);	
	
		// update IBM positions:
		enforce_max_rod_force_torque(nBlocks,nThreads);
		update_rod_position_orientation_no_fluid(nBlocks,nThreads);
		update_bead_position_rods(nBlocks,nThreads);
	}	
	
	cudaDeviceSynchronize();
				
}



// --------------------------------------------------------
// Take step forward for rods IBM (only relaxing inside
// conical nozzle):
// --------------------------------------------------------

void class_rods_ibm3D::stepIBM_Euler_relax_rods_in_nozzle(int nSteps, float lenCylinder, float radInlet, float radOutlet, int nBlocks, int nThreads) 
{
		
	// ----------------------------------------------------------
	//  The Euler algorithm is used to update the 
	//  rod positions, but no fluid is considered.  
	// ----------------------------------------------------------
	
	cout << " " << endl;
	cout << "Relaxing rods to eliminate overlap..." << endl;
	cout << " " << endl;
	
	for (int i=0; i<nSteps; i++) {
		// re-build bin lists for rod beads:
		if (nRods > 1) {
			reset_bin_lists(nBlocks,nThreads);
			build_bin_lists(nBlocks,nThreads);
		}		
	
		// calculate IBM forces:
		zero_bead_forces(nBlocks,nThreads);
		zero_rod_forces_torques_moments(nBlocks,nThreads);
		if (nRods > 1) nonbonded_bead_interactions(nBlocks,nThreads); 
		push_rods_inside_nozzle(lenCylinder,radInlet,radOutlet,nBlocks,nThreads);	
		unwrap_bead_coordinates(nBlocks,nThreads);
		sum_rod_forces_torques_moments(nBlocks,nThreads);	
	
		// update IBM positions:
		enforce_max_rod_force_torque(nBlocks,nThreads);
		update_rod_position_orientation_no_fluid(nBlocks,nThreads);
		update_bead_position_rods(nBlocks,nThreads);
	}	
	
	cudaDeviceSynchronize();
				
}



// --------------------------------------------------------
// Take step forward for rods IBM (only relaxing inside
// 3D periodic box):
// --------------------------------------------------------

void class_rods_ibm3D::stepIBM_Euler_relax_rods_3D_periodic(int nSteps, int nBlocks, int nThreads) 
{
		
	// ----------------------------------------------------------
	//  The Euler algorithm is used to update the 
	//  rod positions, but no fluid is considered.  
	// ----------------------------------------------------------
	
	cout << " " << endl;
	cout << "Relaxing rods to eliminate overlap..." << endl;
	cout << " " << endl;
	
	for (int i=0; i<nSteps; i++) {
		// re-build bin lists for rod beads:
		if (nRods > 1) {
			reset_bin_lists(nBlocks,nThreads);
			build_bin_lists(nBlocks,nThreads);
		}		
	
		// calculate IBM forces:
		zero_bead_forces(nBlocks,nThreads);
		zero_rod_forces_torques_moments(nBlocks,nThreads);
		if (nRods > 1) nonbonded_bead_interactions(nBlocks,nThreads); 
		unwrap_bead_coordinates(nBlocks,nThreads);
		sum_rod_forces_torques_moments(nBlocks,nThreads);	
	
		// update IBM positions:
		enforce_max_rod_force_torque(nBlocks,nThreads);
		update_rod_position_orientation_no_fluid(nBlocks,nThreads);
		update_bead_position_rods(nBlocks,nThreads);
	}	
	
	cudaDeviceSynchronize();
				
}










// **********************************************************************************************
// Calls to CUDA kernels for main calculations
// **********************************************************************************************












// --------------------------------------------------------
// Call to "zero_rod_forces_torques_moments_IBM3D" kernel:
// --------------------------------------------------------

void class_rods_ibm3D::init_rand_kernel(int nBlocks, int nThreads)
{
	init_rand_kernel_IBM3D
	<<<nBlocks,nThreads>>> (states,1234ULL,nRods);
}



// --------------------------------------------------------
// Call to "zero_rod_forces_torques_moments_IBM3D" kernel:
// --------------------------------------------------------

void class_rods_ibm3D::zero_rod_forces_torques_moments(int nBlocks, int nThreads)
{
	zero_rod_forces_torques_moments_IBM3D
	<<<nBlocks,nThreads>>> (rods,nRods);
}



// --------------------------------------------------------
// Call to "set_rod_position_orientation_IBM3D" kernel:
// --------------------------------------------------------

void class_rods_ibm3D::set_rod_position_orientation(int nBlocks, int nThreads)
{
	set_rod_position_orientation_IBM3D
	<<<nBlocks,nThreads>>> (beads,rods,nRods);
}



// --------------------------------------------------------
// Call to "update_bead_positions_rods_IBM3D" kernel:
// --------------------------------------------------------

void class_rods_ibm3D::update_bead_position_rods(int nBlocks, int nThreads)
{
	update_bead_positions_rods_IBM3D
	<<<nBlocks,nThreads>>> (beads,rods,L0,dt,nBeads);
	
	wrap_bead_coordinates_IBM3D
	<<<nBlocks,nThreads>>> (beads,Box,pbcFlag,nBeads);	
}



// --------------------------------------------------------
// Call to "update_bead_positions_rods_singlet_IBM3D" kernel:
// --------------------------------------------------------

void class_rods_ibm3D::update_bead_position_rods_singlet(int nBlocks, int nThreads)
{
	update_bead_positions_rods_singlet_IBM3D
	<<<nBlocks,nThreads>>> (beads,rods,dt,nBeads);
	
	wrap_bead_coordinates_IBM3D
	<<<nBlocks,nThreads>>> (beads,Box,pbcFlag,nBeads);	
}



// --------------------------------------------------------
// Call to "update_bead_positions_rods_IBM3D" kernel:
// --------------------------------------------------------

void class_rods_ibm3D::update_bead_velocity_rods(int nBlocks, int nThreads)
{
	update_bead_velocity_rods_IBM3D
	<<<nBlocks,nThreads>>> (beads,Box,pbcFlag,dt,nBeads);
}



// --------------------------------------------------------
// Call to "update_rod_position_orientation_IBM3D" kernel:
// --------------------------------------------------------

void class_rods_ibm3D::update_rod_position_orientation(int nBlocks, int nThreads)
{
	update_rod_position_orientation_IBM3D
	<<<nBlocks,nThreads>>> (rods,dt,fricT,fricR,nRods);
	
	wrap_rod_coordinates_IBM3D
	<<<nBlocks,nThreads>>> (rods,Box,pbcFlag,nRods);	
}



// --------------------------------------------------------
// Call to "update_rod_position_orientation_fluid_IBM3D" kernel:
// --------------------------------------------------------

void class_rods_ibm3D::update_rod_position_orientation_fluid(int nBlocks, int nThreads)
{
	update_rod_position_orientation_fluid_IBM3D
	<<<nBlocks,nThreads>>> (rods,dt,nRods);
	
	wrap_rod_coordinates_IBM3D
	<<<nBlocks,nThreads>>> (rods,Box,pbcFlag,nRods);	
}



// --------------------------------------------------------
// Call to "update_rod_position_orientation_no_fluid_IBM3D" kernel:
// --------------------------------------------------------

void class_rods_ibm3D::update_rod_position_orientation_no_fluid(int nBlocks, int nThreads)
{
	update_rod_position_orientation_no_fluid_IBM3D
	<<<nBlocks,nThreads>>> (rods,dt,nRods);
		
	wrap_rod_coordinates_IBM3D
	<<<nBlocks,nThreads>>> (rods,Box,pbcFlag,nRods);	
}



// --------------------------------------------------------
// Call to "update_rod_position_fluid_IBM3D" kernel: 
// --------------------------------------------------------

void class_rods_ibm3D::update_rod_position_fluid(int nBlocks, int nThreads)
{
	update_rod_position_fluid_IBM3D
	<<<nBlocks,nThreads>>> (rods,dt,fricT,nRods);
	
	wrap_rod_coordinates_IBM3D
	<<<nBlocks,nThreads>>> (rods,Box,pbcFlag,nRods);	
}



// --------------------------------------------------------
// Call to "assign_velocity_to_backfill_rods_IBM3D" kernel: 
// --------------------------------------------------------

void class_rods_ibm3D::assign_velocity_to_backfill_rods(float backfillVel, int nBlocks, int nThreads)
{
	assign_velocity_to_backfill_rods_IBM3D
	<<<nBlocks,nThreads>>> (rods,backfillVel,nRods);	
}



// --------------------------------------------------------
// Call to "move_rod_back_to_inlet_IBM3D" kernel: 
// --------------------------------------------------------

void class_rods_ibm3D::move_rod_back_to_inlet(float radInlet, float radOutlet, int nBlocks, int nThreads)
{
	move_rod_back_to_inlet_IBM3D
	<<<nBlocks,nThreads>>> (rods,Box,L0,radInlet,radOutlet,nBeadsPerRod,nRods);	
}



// --------------------------------------------------------
// Call to "move_rod_back_to_inlet_random_IBM3D" kernel: 
// --------------------------------------------------------

void class_rods_ibm3D::move_rod_back_to_inlet_random(float lenInlet, float radInlet, float radOutlet, int nBlocks, int nThreads)
{
	move_rod_back_to_inlet_random_IBM3D
	<<<nBlocks,nThreads>>> (rods,Box,L0,lenInlet,radInlet,radOutlet,nBeadsPerRod,nRods,states);	
}



// --------------------------------------------------------
// Call to "zero_bead_forces_IBM3D" kernel:
// --------------------------------------------------------

void class_rods_ibm3D::zero_bead_forces(int nBlocks, int nThreads)
{
	zero_bead_forces_IBM3D
	<<<nBlocks,nThreads>>> (beads,nBeads);
}



// --------------------------------------------------------
// Call to "zero_bead_forces_IBM3D" kernel:
// --------------------------------------------------------

void class_rods_ibm3D::zero_stresslet(int nBlocks, int nThreads)
{
	zero_stresslet_IBM3D
	<<<nBlocks,nThreads>>> (Stresslet);
}



// --------------------------------------------------------
// Call to "enforce_max_node_force_IBM3D" kernel:
// --------------------------------------------------------

void class_rods_ibm3D::enforce_max_bead_force(int nBlocks, int nThreads)
{
	enforce_max_bead_force_IBM3D
	<<<nBlocks,nThreads>>> (beads,beadFmax,nBeads);
}



// --------------------------------------------------------
// Call to "enforce_max_rod_force_torque_IBM3D" kernel:
// --------------------------------------------------------

void class_rods_ibm3D::enforce_max_rod_force_torque(int nBlocks, int nThreads)
{
	enforce_max_rod_force_torque_IBM3D
	<<<nBlocks,nThreads>>> (rods,rodFmax,rodTmax,nRods);
}



// --------------------------------------------------------
// Call to "sum_rod_forces_torques_moments_IBM3D" kernel:
// --------------------------------------------------------

void class_rods_ibm3D::sum_rod_forces_torques_moments(int nBlocks, int nThreads)
{
	sum_rod_forces_torques_moments_IBM3D
	<<<nBlocks,nThreads>>> (beads,rods,nBeadsPerRod,nBeads);
}



// --------------------------------------------------------
// Call to "sum_rod_forces_torques_moments_IBM3D" kernel:
// --------------------------------------------------------

void class_rods_ibm3D::sum_bead_rod_stresslet(int nBlocks, int nThreads)
{
	sum_bead_rod_stresslet_IBM3D
	<<<nBlocks,nThreads>>> (beads,rods,Stresslet,nBeadsPerRod,nBeads);
}



// --------------------------------------------------------
// Call to "sum_rod_forces_torques_moments_IBM3D" kernel:
// --------------------------------------------------------

void class_rods_ibm3D::add_gravity_force_to_beads(float Fzgrav, int nBlocks, int nThreads)
{
	add_gravity_force_to_beads_IBM3D
	<<<nBlocks,nThreads>>> (beads,Fzgrav,nBeads);
}



// --------------------------------------------------------
// Call to "unwrap_bead_coordinates_IBM3D" kernel:
// --------------------------------------------------------

void class_rods_ibm3D::unwrap_bead_coordinates(int nBlocks, int nThreads)
{
	unwrap_bead_coordinates_rods_IBM3D
	<<<nBlocks,nThreads>>> (beads,rods,Box,pbcFlag,nBeads);
}



// --------------------------------------------------------
// Call to "wrap_bead_coordinates_IBM3D" kernel:
// --------------------------------------------------------

void class_rods_ibm3D::wrap_bead_coordinates(int nBlocks, int nThreads)
{
	wrap_bead_coordinates_IBM3D
	<<<nBlocks,nThreads>>> (beads,Box,pbcFlag,nBeads);
}



// --------------------------------------------------------
// Call to kernel that builds the binMap array:
// --------------------------------------------------------

void class_rods_ibm3D::build_binMap(int nBlocks, int nThreads)
{
	if (nRods > 1) {
		if (!binsFlag) cout << "Warning: IBM bin arrays have not been initialized" << endl;	
		build_binMap_for_beads_IBM3D
		<<<nBlocks,nThreads>>> (bins);			
	}	
}



// --------------------------------------------------------
// Call to kernel that builds the cellMap array for radix-sorting:
// --------------------------------------------------------

void class_rods_ibm3D::build_cellMap_radix(int nBlocks, int nThreads)
{
	if (nRods > 1) {
		if (!binsFlag) cout << "Warning: IBM bin arrays have not been initialized" << endl;	
		build_radix_cellMap_IBM3D
		<<<nBlocks,nThreads>>> (radix);			
	}	
}



// --------------------------------------------------------
// Call to kernel that resets bin lists:
// --------------------------------------------------------

void class_rods_ibm3D::reset_bin_lists(int nBlocks, int nThreads)
{
	if (nRods > 1) {
		if (!binsFlag) cout << "Warning: IBM bin arrays have not been initialized" << endl;		
		reset_bin_lists_for_beads_IBM3D
		<<<nBlocks,nThreads>>> (bins);
	}	
}

 

// --------------------------------------------------------
// Call to kernel that builds bin lists:
// --------------------------------------------------------

void class_rods_ibm3D::build_bin_lists(int nBlocks, int nThreads)
{
	if (nRods > 1) {
		if (!binsFlag) cout << "Warning: IBM bin arrays have not been initialized" << endl;		
		build_bin_lists_for_beads_IBM3D
		<<<nBlocks,nThreads>>> (beads,bins,Box,nBeads);		
	}	
}



// --------------------------------------------------------
// Call to kernel that calculates nonbonded forces:
// --------------------------------------------------------

void class_rods_ibm3D::nonbonded_bead_interactions(int nBlocks, int nThreads)
{
	if (nRods > 1) {
		if (!binsFlag) cout << "Warning: IBM bin arrays have not been initialized" << endl;								
		nonbonded_bead_interactions_IBM3D
		<<<nBlocks,nThreads>>> (beads,bins,repA,repD,lubforceMax,nBeads,Box,pbcFlag);
	}	
}



// --------------------------------------------------------
// Call to kernel that calculates nonbonded forces:
// --------------------------------------------------------

void class_rods_ibm3D::nonbonded_bead_interactions_with_friction(int nBlocks, int nThreads)
{
	if (nRods > 1) {
		if (!binsFlag) cout << "Warning: IBM bin arrays have not been initialized" << endl;								
		nonbonded_bead_interactions_with_friction_IBM3D
		<<<nBlocks,nThreads>>> (beads,bins,repA,repD,lubforceMax,nBeads,Box,pbcFlag);
	}	
}



// --------------------------------------------------------
// Call to kernel that calculates nonbonded forces:
// --------------------------------------------------------

void class_rods_ibm3D::nonbonded_bead_interactions_with_virial(int nBlocks, int nThreads)
{
	if (nRods > 1) {
		if (!binsFlag) cout << "Warning: IBM bin arrays have not been initialized" << endl;								
		nonbonded_bead_interactions_with_virial_IBM3D
		<<<nBlocks,nThreads>>> (beads,Stresslet,bins,repA,repD,lubforceMax,nBeads,Box,pbcFlag);
	}	
}



// --------------------------------------------------------
// Call to kernel that calculates nonbonded forces using
// radix-sort:
// --------------------------------------------------------

void class_rods_ibm3D::radix_nonbonded_bead_interactions_with_friction(int nBlocks, int nThreads)
{
	if (nRods > 1) {
		
		if (!binsFlag) cout << "Warning: IBM radix arrays have not been initialized" << endl;								
		
		// calculate new cell hashes and reset particle indices
		calculate_radix_cellIDs_per_bead_IBM3D
		<<<nBlocks,nThreads>>> (beads,radix,Box,nBeads);
		cudaDeviceSynchronize();
		
		// sort bead indices by their updated cell hash
	    thrust::device_ptr<int> th_hashes_ptr(radix.particleCellIDs);
	    thrust::device_ptr<int> th_indices_ptr(radix.particleIndices);    
	    thrust::sort_by_key(th_hashes_ptr, th_hashes_ptr + nBeads, th_indices_ptr);
		cudaDeviceSynchronize();
		
		// reset cell start & end indices to -1 every step
		cudaMemset(radix.cellStart, -1, radix.nCells*sizeof(int));
		cudaMemset(radix.cellEnd,   -1, radix.nCells*sizeof(int));
		cudaDeviceSynchronize();
		
		// find starting and ending indices for occupied cells
		calculate_radix_cell_offsets_IBM3D
		<<<nBlocks,nThreads>>> (beads,radix,nBeads);
		cudaDeviceSynchronize();
		
		// calculate non-bonded forces		
		nonbonded_bead_interactions_with_friction_radix_IBM3D
		<<<nBlocks,nThreads>>> (beads,radix,repA,repD,lubforceMax,nBeads,Box,pbcFlag);
	}	
}



// --------------------------------------------------------
// Re-order the beads array so that beads near one another
// are close together in memory, which is good for radix-sort:
// --------------------------------------------------------

void class_rods_ibm3D::radix_reorder_beads(int nBlocks, int nThreads)
{
	if (nRods > 1) {
		
		if (!binsFlag) cout << "Warning: IBM radix arrays have not been initialized" << endl;								
				
		// calculate new cell hashes and reset particle indices
		calculate_radix_cellIDs_per_bead_IBM3D
		<<<nBlocks,nThreads>>> (beads,radix,Box,nBeads);
		cudaDeviceSynchronize();
		
		// sort bead indices by their updated cell hash
	    thrust::device_ptr<int> th_hashes_ptr(radix.particleCellIDs);
	    thrust::device_ptr<int> th_indices_ptr(radix.particleIndices);    
	    thrust::sort_by_key(th_hashes_ptr, th_hashes_ptr + nBeads, th_indices_ptr);
		cudaDeviceSynchronize();
		
		// allocate temporary buffer just for this reordering step:
		beadrod* beads_sorted = nullptr;
		cudaMalloc(&beads_sorted, nBeads*sizeof(beadrod));
		cudaDeviceSynchronize();
		
	    // gather beads into contiguous sorted layout
	    thrust::device_ptr<beadrod> beads_ptr(beads);
	    thrust::device_ptr<beadrod> beads_sorted_ptr(beads_sorted);
		//thrust::device_ptr<int> th_indices_ptr(radix.particleIndices);  // already declared
	    thrust::gather(th_indices_ptr, th_indices_ptr + nBeads, beads_ptr, beads_sorted_ptr);
		cudaDeviceSynchronize();
		
	    // swap pointer and free temporary memory
	    cudaFree(beads);
	    beads = beads_sorted;
		cudaDeviceSynchronize();
		
		// update bead index mapping
		update_new_bead_indices_IBM3D
		<<<nBlocks,nThreads>>> (radix,nBeads);
		cudaDeviceSynchronize();
		
		// update rod data
		update_rod_bead_indices_IBM3D
		<<<nBlocks,nThreads>>> (rods,radix,nRods);
		cudaDeviceSynchronize();
		
		/*
		// find starting and ending indices for occupied cells
		calculate_radix_cell_offsets_IBM3D
		<<<nBlocks,nThreads>>> (beads,radix,nBeads);
		cudaDeviceSynchronize();
		*/
		
	}	
}



// --------------------------------------------------------
// Call to kernel that calculates wall forces in y-dir:
// --------------------------------------------------------

void class_rods_ibm3D::wall_forces_ydir(int nBlocks, int nThreads)
{
	bead_wall_forces_ydir_IBM3D
	<<<nBlocks,nThreads>>> (beads,Box,repA,repD,nBeads);
}



// --------------------------------------------------------
// Call to kernel that calculates wall forces in z-dir:
// --------------------------------------------------------

void class_rods_ibm3D::wall_forces_zdir(int nBlocks, int nThreads)
{
	bead_wall_forces_zdir_IBM3D
	<<<nBlocks,nThreads>>> (beads,Box,repA,repD,nBeads);
}



// --------------------------------------------------------
// Call to kernel that calculates wall forces in y-dir
// and z-dir:
// --------------------------------------------------------

void class_rods_ibm3D::wall_forces_ydir_zdir(int nBlocks, int nThreads)
{
	bead_wall_forces_ydir_zdir_IBM3D
	<<<nBlocks,nThreads>>> (beads,Box,repA,repD,nBeads);
}



// --------------------------------------------------------
// Call to kernel that calculates wall forces in radial
// direction for cylindrical channel:
// --------------------------------------------------------

void class_rods_ibm3D::compute_wall_forces_cylinder(float chRad, int nBlocks, int nThreads)
{
	bead_wall_forces_cylinder_IBM3D
	<<<nBlocks,nThreads>>> (beads,Box,chRad,repWall,repD/2.0,fricWall,nBeads);
}



// --------------------------------------------------------
// Call to kernel that calculates wall forces in radial
// direction for nozzle channel:
// --------------------------------------------------------

void class_rods_ibm3D::compute_wall_forces_nozzle(float lenCylinder, float radInlet, float radOutlet, int nBlocks, int nThreads)
{
	bead_wall_forces_nozzle_IBM3D
	<<<nBlocks,nThreads>>> (beads,rods,Box,lenCylinder,radInlet,radOutlet,repWall,repD/2.0,
	                        fricWall_smooth,fricWall_anchor,lubforceMax,nBeads);
}



// --------------------------------------------------------
// Call to kernel that checks if a rod is touching nozzle wall:
// --------------------------------------------------------

void class_rods_ibm3D::check_if_rod_contacting_nozzle(float lenCylinder, float radInlet, float radOutlet, int nBlocks, int nThreads)
{
	check_if_rod_contacting_nozzle_IBM3D
	<<<nBlocks,nThreads>>> (beads,rods,Box,lenCylinder,radInlet,radOutlet,repD/2.0,nBeads);
}



// --------------------------------------------------------
// Call to kernel that pushes rods inside a sphere:
// --------------------------------------------------------

void class_rods_ibm3D::push_beads_inside_sphere(float xs, float ys, float zs, float rs, 
                                                int nBlocks, int nThreads)
{
	push_beads_into_sphere_IBM3D
	<<<nBlocks,nThreads>>> (beads,xs,ys,zs,rs,nBeads);
}



// --------------------------------------------------------
// Call to kernel that pushes rods inside a cylinder:
// --------------------------------------------------------

void class_rods_ibm3D::push_rods_inside_cylinder(float chRad, int nBlocks, int nThreads)
{
	push_beads_into_cylinder_IBM3D
	<<<nBlocks,nThreads>>> (beads,Box,chRad,repA,repD,nBeads);
}



// --------------------------------------------------------
// Call to kernel that pushes rods inside a duct:
// --------------------------------------------------------

void class_rods_ibm3D::push_rods_inside_duct(int nBlocks, int nThreads)
{
	push_beads_into_duct_IBM3D
	<<<nBlocks,nThreads>>> (beads,Box,repA,repD,nBeads);
}



// --------------------------------------------------------
// Call to kernel that pushes rods inside a slit:
// --------------------------------------------------------

void class_rods_ibm3D::push_rods_inside_slit(int nBlocks, int nThreads)
{
	push_beads_into_slit_IBM3D
	<<<nBlocks,nThreads>>> (beads,Box,repA,repD,nBeads);
}



// --------------------------------------------------------
// Call to kernel that pushes rods inside a cylinder:
// --------------------------------------------------------

void class_rods_ibm3D::push_rods_inside_nozzle(float lenCylinder, float radInlet, float radOutlet, int nBlocks, int nThreads)
{
	push_beads_into_nozzle_IBM3D
	<<<nBlocks,nThreads>>> (beads,Box,lenCylinder,radInlet,radOutlet,repA,repD,nBeads);
}











// **********************************************************************************************
// Analysis and Geometry calculations done by the host (CPU)
// **********************************************************************************************












// --------------------------------------------------------
// Write IBM output to file:
// --------------------------------------------------------

void class_rods_ibm3D::write_output(std::string tagname, int tagnum)
{
	write_vtk_immersed_boundary_3D_rods(tagname,tagnum,
	nBeads,nBeadsPerRod,nRods,beadsH,rodsH);
}



// --------------------------------------------------------
// Unwrap bead coordinates based on difference between bead
// position and the rod's center bead position:
// --------------------------------------------------------

void class_rods_ibm3D::unwrap_bead_coordinates()
{
	for (int i=0; i<nBeads; i++) {
		int f = beadsH[i].rodID;
		int j = rodsH[f].centerBead;
		float3 rij = beadsH[j].r - beadsH[i].r;
		beadsH[i].r = beadsH[i].r + roundf(rij/Box)*Box*pbcFlag; // PBC's
		beadsH[i].rm1 = beadsH[i].rm1 + roundf(rij/Box)*Box*pbcFlag; // PBC's	
	}	
}



// --------------------------------------------------------
// Check if two cylindrically-shaped capsules are overlapping,
// assuming their major axis is alligned in the x-direction.
//
// Also, assuming PBC's in the x-direction ONLY.
//
// --------------------------------------------------------

bool class_rods_ibm3D::cylinder_overlap(float3 iCOM, float3 jCOM, float L, float R, float sepMin)
{
	bool flag = false;
		
	// 1st: check how close cylinders are in the x-dir:
	float3 dr = iCOM - jCOM;
	dr -= roundf(dr/Box)*Box;	
	if (abs(dr.x) > (L + sepMin)) {
		return flag;  // (return if cylinders are not close enough in x-dir)
	}
	
	// 2nd: check how close cylinders are in the yz-plane:
	float ryz = sqrt(dr.y*dr.y + dr.z*dr.z);	
	if (ryz < (2*R + sepMin)) {
		flag = true;
	}
	
	return flag;	
}



// --------------------------------------------------------
// Output the rod orientation, position, and radial position
// inside cylindrical channel
// --------------------------------------------------------

void class_rods_ibm3D::orientation_in_cylindrical_channel(int step)
{
	
	// -----------------------------------------
	// Define the file location and name:
	// -----------------------------------------
	
	ofstream outfile;
	std::stringstream filenamecombine;
	filenamecombine << "vtkoutput/" << "rod_orientation.dat";
	string filename = filenamecombine.str();
	outfile.open(filename.c_str(), ios::out | ios::app);
	
	// Right-align all numerical outputs globally
	outfile << std::right;
	
	// -----------------------------------------
	// Loop over the rods:  
	// -----------------------------------------
		
	for (int r=0; r<nRods; r++) {		
		
		// radial distance to channel centerline:
		float ymid = (Box.y-1.0)/2.0;
		float zmid = (Box.z-1.0)/2.0;
		float yi = rodsH[r].r.y - ymid;
		float zi = rodsH[r].r.z - zmid;
		float ri = sqrt(yi*yi + zi*zi);
		
		// print the first few columns which are integers:
		outfile << setw(10) << step;
		outfile << setw(8)  << r;
		outfile << setw(4)  << rodsH[r].wallContact;
		outfile << setw(4)  << rodsH[r].nContacts;
				
		// print the floats:
		outfile << std::fixed << std::setprecision(4);
		outfile << setw(10) << rodsH[r].p.x << setw(10) << rodsH[r].p.y << setw(10) << rodsH[r].p.z;
		outfile << setw(10) << rodsH[r].r.x << setw(10) << rodsH[r].r.y << setw(10) << rodsH[r].r.z;
		outfile << setw(10) << ri;
		outfile << std::fixed << std::setprecision(7);
		outfile << setw(12) << rodsH[r].v.x << setw(12) << rodsH[r].v.y << setw(12) << rodsH[r].v.z;
		outfile << endl;
		
		/*
		// print data:
		outfile << fixed << setprecision(4) << step << "  " << r << "  " << rodsH[r].p.x << "  " 
			                                                             << rodsH[r].p.y << "  " 
																		 << rodsH[r].p.z << "  "
																		 << rodsH[r].r.x << "  "
																		 << rodsH[r].r.y << "  " 
																		 << rodsH[r].r.z << "  "
																		 << ri << endl;	
		*/	
	}

}



// --------------------------------------------------------
// Output the rod orientation, position, and radial position
// inside cylindrical channel
// --------------------------------------------------------

void class_rods_ibm3D::output_stresslet_tensor(int step)
{
	
	// -----------------------------------------
	// Define the file location and name:
	// -----------------------------------------
	
	ofstream outfile;
	std::stringstream filenamecombine;
	filenamecombine << "vtkoutput/" << "stresslet.dat";
	string filename = filenamecombine.str();
	outfile.open(filename.c_str(), ios::out | ios::app);
	
	// -----------------------------------------
	// print stresslet values:
	// -----------------------------------------
	
	float V = Box.x*Box.y*Box.z;
	float nu = 1.0/6.0;
	float shearrate = 0.001;  // assumed!
	float Sigzx = nu*shearrate + StressletH[0].xz/V;
	float etaEff = Sigzx/nu/shearrate;
	
	cout << etaEff << endl;
	
	outfile << fixed << setprecision(4) << step << "  " << StressletH[0].xx << "  " << StressletH[0].xy << "  " << StressletH[0].xz 
		                                        << "  " << StressletH[0].yx << "  " << StressletH[0].yy << "  " << StressletH[0].yz 
												<< "  " << StressletH[0].zx << "  " << StressletH[0].zy << "  " << StressletH[0].zz << endl;

}



// --------------------------------------------------------
// Sum the number of rods that have passed through the 
// nozzle outlet
// --------------------------------------------------------

void class_rods_ibm3D::sum_rod_cummulative_outflux(int step)
{
	
	// -----------------------------------------
	// Define the file location and name:
	// -----------------------------------------
	
	ofstream outfile;
	std::stringstream filenamecombine;
	filenamecombine << "vtkoutput/" << "rod_outlet_flux.dat";
	string filename = filenamecombine.str();
	outfile.open(filename.c_str(), ios::out | ios::app);
	
	// Right-align all numerical outputs globally
	outfile << std::right;
	
	// -----------------------------------------
	// Output the cummulative number of rods 
	// that have exited the nozzle:
	// -----------------------------------------	
	
	int nCummlativeOut = 0;
	for (int i=1; i<nRods; i++) {
		nCummlativeOut += rodsH[i].nResets;
	}
	
	outfile << setw(10) << step;
	outfile << setw(4)  << nCummlativeOut << endl;
	
}



// --------------------------------------------------------
// Count the number of rod-rod contacts by determining
// how many rod-rod pairs are overlapping
// --------------------------------------------------------

void class_rods_ibm3D::count_rod_rod_contacts()
{
	// reset the number of contacts per rod:
	for (int i=1; i<nRods; i++) {
		rodsH[i].nContacts = 0;
	}
	
	// loop over rod pairs & check for overlaps:
	for (int i=1; i<nRods; i++) {
		for (int j=0; j<i; j++) {
			if (check_rod_overlap(rodsH[i], rodsH[j])) {
				rodsH[i].nContacts++;
				rodsH[j].nContacts++;
			}			
		}	
	}
	
}



// --------------------------------------------------------
// Returns true if the axis SEPARATES the rods (i.e., NO overlap)
// --------------------------------------------------------

bool class_rods_ibm3D::check_rod_overlap(rod rod1, rod rod2)
{
	// separation vector:
	float3 R12 = rod1.r - rod2.r;
	
	// 1. Cylinder Face Normals (P1, P2)
	if (is_separating_axis(rod1.p, R12, rod1, rod2)) return false;
	if (is_separating_axis(rod2.p, R12, rod1, rod2)) return false;

	// 2. Cross Product of Orientation Axes (P1 x P2)
	float3 P1xP2 = cross(rod1.p, rod2.p);
	if (is_separating_axis(P1xP2, R12, rod1, rod2)) return false;

	// 3. Cross Products with Center Displacement Vector R12
	if (is_separating_axis(cross(rod1.p, R12), R12, rod1, rod2)) return false;
	if (is_separating_axis(cross(rod2.p, R12), R12, rod1, rod2)) return false;

	// 4. Rim/Rim and Edge Interaction Axes
	if (is_separating_axis(cross(rod1.p, P1xP2), R12, rod1, rod2)) return false;
	if (is_separating_axis(cross(rod2.p, P1xP2), R12, rod1, rod2)) return false;
	
	// No separating axis found -> Cylinders overlap
	return true;
}
	


// --------------------------------------------------------
// Returns true if the axis SEPARATES the rods (i.e., NO overlap)
// --------------------------------------------------------

bool class_rods_ibm3D::is_separating_axis(float3 u_dir, float3 R12, rod rod1, rod rod2)
{
	// Check that the candidate axis is not a zero vector
	float len_sq = length2(u_dir);
	if (len_sq < 1e-6f) return false;  // Degenerate cross product (e.g., parallel vectors)

	// Normalize candidate axis
	float inv_len = 1.0f / std::sqrt(len_sq);
	float3 u = make_float3(u_dir.x * inv_len, u_dir.y * inv_len, u_dir.z * inv_len);
	
	float r1 = rod1.rad;
	float r2 = rod2.rad;
	float h1 = rod1.ar*r1;
	float h2 = rod2.ar*r2;
	
	// Projected distance between center points
	float center_dist = std::abs(dot(R12, u));

	// Rod 1 half-extent along axis u
	float dot1 = dot(rod1.p, u);
	float sin1_sq = std::max(0.0f, 1.0f - dot1 * dot1);
	float extent1 = h1 * std::abs(dot1) + r1 * std::sqrt(sin1_sq);

	// Rod 2 half-extent along axis u
	float dot2 = dot(rod2.p, u);
	float sin2_sq = std::max(0.0f, 1.0f - dot2 * dot2);
	float extent2 = h2 * std::abs(dot2) + r2 * std::sqrt(sin2_sq);

	// Separation condition along axis u
	return center_dist > (extent1 + extent2);
}






