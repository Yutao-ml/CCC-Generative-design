import com.comsol.model.*;
import com.comsol.model.util.*;
import java.util.Arrays;
import java.nio.file.*;
import java.nio.charset.StandardCharsets;

public class FaceBalance {
    private static boolean has(String[] values, String value) {
        return Arrays.asList(values).contains(value);
    }
    private static void log(String s) { System.out.println(s); }
    public static void main(String[] args) throws Exception {
        if (args.length < 9 || (args.length - 4) % 5 != 0)
            throw new IllegalArgumentException("template outputDirectory mode pressurePa (id f1 f2 f3 f4)+");
        String template=args[0], mode=args[2], pressure=args[3];
        if (!has(new String[]{"legacy","fixed","balanced"},mode)) throw new IllegalArgumentException(mode);
        boolean balanced=mode.equals("balanced"), fixed=mode.equals("fixed");
        ModelUtil.initStandalone(false);
        Model model=ModelUtil.load("Gen2", template);
        ModelNode comp=model.component("comp1");
        comp.variable("var1").set("sig_c", "1.67e4[S/m]");
        comp.variable("var1").set("sig_mul", "1e-6[S/m]");
        comp.variable("var1").set("nu_c", "0.25");
        comp.variable("var1").set("nu_mul", "0.2");
        comp.variable("var1").set("th_c", "0.35");
        comp.variable("var1").set("s_c", "0.055");
        comp.variable("var1").set("phase_C", "flc2hs(phi_C-th_c,s_c)");
        comp.variable("var1").set("cer_w", "flc2hs(0.5-phase_C,0.055)");
        comp.variable("var1").set("weight", "flc2hs(phi_C-th_p,s_w)");
        comp.variable("var1").set("rho_eff", "1.2[kg/m^3]+(rho_mat-1.2[kg/m^3])*weight");
        comp.variable("var1").set("Cp_eff", "1004[J/(kg*K)]+(Cp_mat-1004[J/(kg*K)])*weight");
        comp.variable("var1").set("k_eff", "0.026[W/(m*K)]+g_thermal*(k_mat-0.026[W/(m*K)])*weight");
        comp.variable("var1").set("E_eff", "1e6[Pa]+(E_mat-1e6[Pa])*weight");
        comp.variable("var1").set("alpha_eff", "Rp_mat*weight");
        comp.variable("var1").set("nu_eff", "nu_mat*weight");
        comp.variable("var1").set("eps_eff", "1+(eps_mat-1)*weight");
        comp.variable("var1").set("sig_eff", "g_contact*((1-weight)*1e-5[S/m]+weight*(1e-3[S/m]+24.999[S/m]*flc2hs(phi_C-0.03,0.005)*(abs(phi_C-0.03)/0.30)^2))");
        model.param().set("g_contact","0.0062");
        model.param().set("g_thermal","0.12");
        model.param().set("scaffold_gain","0");
        model.param().set("P_comp", pressure+"[Pa]");
        model.param().set("p_mech","1");
        if (!has(comp.physics("solid").feature().tags(), "rms_gen21"))
            comp.physics("solid").feature().create("rms_gen21","RigidMotionSuppression",3);
        comp.physics("solid").feature("rms_gen21").selection().set(new int[]{1});
        comp.physics("solid").feature("rms_gen21").active(!fixed);
        comp.physics("solid").feature("fix1").selection().set(new int[]{1});
        comp.physics("solid").feature("fix1").active(fixed);
        if (has(comp.physics("solid").feature().tags(),"roller_gen21"))
            comp.physics("solid").feature("roller_gen21").active(false);
        if (!has(comp.physics("solid").feature().tags(),"bndl_gen2"))
            comp.physics("solid").feature().create("bndl_gen2","BoundaryLoad",2);
        comp.physics("solid").feature("bndl_gen2").selection().set(balanced ? new int[]{1,6}:new int[]{6});
        comp.physics("solid").feature("bndl_gen2").set("forceType","FollowerPressure");
        comp.physics("solid").feature("bndl_gen2").set("pressure","p_mech*P_comp");
        comp.mesh("mesh1").feature("map1").feature("dis1").set("numelem",12);
        comp.mesh("mesh1").feature("swe1").feature("dis1").set("numelem",3);
        comp.mesh("mesh1").run();
        for (int i: new int[]{1,6}) {
            String name="intFace"+i;
            comp.cpl().create(name,"Integration","geom1");
            comp.cpl(name).selection().geom("geom1",2);
            comp.cpl(name).selection().set(new int[]{i});
        }
        comp.cpl().create("intVol","Integration","geom1");
        comp.cpl("intVol").selection().geom("geom1",3);
        comp.cpl("intVol").selection().set(new int[]{1});
        if (has(model.study().tags(),"std2")) model.study().remove("std2");
        model.study().create("std2");
        model.study("std2").create("stat","Stationary");
        model.study("std2").feature("stat").set("activate",new String[]{"ec","off","ht","off","solid","on"});
        model.result().numerical().create("balance","EvalGlobal");
        NumericalFeature ev=model.result().numerical("balance");
        String[] names={"x0_um","xL_um","y0_um","z0_um","yL_um","zL_um","A0_um2","AL_um2","u0_um","uL_um","Rx_N","Ry_N","Rz_N","Mx_Nm","My_Nm","Mz_Nm","U_J","peak_ratio","V_um3"};
        String[] expr={"intFace1(x)/intFace1(1)","intFace6(x)/intFace6(1)",
            "intFace1(y)/intFace1(1)","intFace1(z)/intFace1(1)","intFace6(y)/intFace6(1)","intFace6(z)/intFace6(1)",
            "intFace1(1)","intFace6(1)","intFace1(u)/intFace1(1)","intFace6(u)/intFace6(1)",
            "solid.RFtotalx","solid.RFtotaly","solid.RFtotalz","solid.RMtotalx","solid.RMtotaly","solid.RMtotalz",
            "intVol(solid.Ws)","maxop1(solid.misesGp/E_eff)","intVol(1)"};
        String[] units={"um","um","um","um","um","um","um^2","um^2","um","um","N","N","N","N*m","N*m","N*m","J","1","um^3"};
        for (int index=4;index<args.length;index+=5) {
            String id=args[index];
            for (int j=0;j<4;j++) model.func("int"+(j+1)).importData(args[index+1+j]);
            for (String tag: model.sol().tags()) model.sol(tag).clearSolution();
            model.study("std2").run();
            ev.set("data","dset2");
            ev.set("expr",expr);
            ev.set("unit",units);
            double[][] vals=ev.getReal();
            String out="record_id,condition,pressure_Pa,"+String.join(",",names)+"\n"+id+","+mode+","+pressure;
            for (int i=0;i<names.length;i++) out+=","+Double.toString(vals[i][0]);
            log("RESULT,"+out.replace("\n","\nROW,"));
            log("COMPLETE "+id);
        }
        ModelUtil.remove("Gen2");
    }
}

